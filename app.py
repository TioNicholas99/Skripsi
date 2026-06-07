import os, re, json, time, uuid, traceback
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, Form, Body, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from transformers import AutoTokenizer, AutoModel
import uvicorn

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "indobenchmark/indobert-base-p2"
PT_PATH    = "best_indobert_summarizer.pt"

app       = FastAPI(title="PKN Summarizer")
templates = Jinja2Templates(directory="templates")

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Logging ───────────────────────────────────────────────────────────────────
@app.middleware("http")
async def _log(request: Request, call_next):
    print(f"[REQ] {request.method} {request.url.path}")
    response = await call_next(request)
    print(f"[RES] {response.status_code}")
    return response

# ── Error Handler ─────────────────────────────────────────────────────────────
@app.exception_handler(StarletteHTTPException)
async def _http_error(request: Request, exc: StarletteHTTPException):
    return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

@app.exception_handler(RequestValidationError)
async def _validation(request: Request, exc: RequestValidationError):
    fields = [f"{e['loc'][-1]}: {e['msg']}" for e in exc.errors()]
    return JSONResponse({"error": f"Data tidak valid — {'; '.join(fields)}"}, status_code=422)

@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    print(traceback.format_exc())
    return JSONResponse({"error": f"Server error: {exc}"}, status_code=500)

# ── Model ─────────────────────────────────────────────────────────────────────
class IndoBERTSummarizer(nn.Module):
    def __init__(self, model_name, num_labels=2, dropout=0.1):
        super().__init__()
        self.bert       = AutoModel.from_pretrained(model_name)
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls = self.dropout(out.last_hidden_state[:, 0, :])
        return self.classifier(cls)

# ── Global State ──────────────────────────────────────────────────────────────
tokenizer = None
model     = None

# cache hasil analisis: doc_id -> {node_id: content}
DOC_CACHE = {}
DOC_ORDER = []
MAX_DOCS  = 20

def cache_put(doc_id, nodes):
    DOC_CACHE[doc_id] = nodes
    DOC_ORDER.append(doc_id)
    while len(DOC_ORDER) > MAX_DOCS:
        old = DOC_ORDER.pop(0)
        DOC_CACHE.pop(old, None)

@app.on_event("startup")
async def load_model():
    global tokenizer, model

    try:
        import multipart
        print("[OK] python-multipart tersedia")
    except ImportError:
        print("[FATAL] pip install python-multipart")

    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model     = IndoBERTSummarizer(MODEL_NAME)

        if os.path.exists(PT_PATH):
            model.load_state_dict(torch.load(PT_PATH, map_location=DEVICE))
            print(f"[OK] Fine-tuned model loaded dari {PT_PATH}")
        else:
            print(f"[WARN] {PT_PATH} tidak ditemukan → pakai base model")

        model.to(DEVICE).eval()

    except Exception as e:
        print(f"[ERROR] Gagal load model: {e}")
        print(traceback.format_exc())

# ── Ekstraksi & Pembersihan Teks ────────────────────────────────────────────────
def extract_pdf(content: bytes) -> str:
    try:
        import fitz
        doc = fitz.open(stream=content, filetype="pdf")
        return "\n".join(page.get_text() for page in doc)
    except ImportError:
        return ""

def clean_text(raw: str) -> str:
    # gabung kata yang terpotong akibat hyphenation di PDF: "perun- dang" -> "perundang"
    return re.sub(r'([A-Za-z])-\s+([a-z])', r'\1\2', raw)

def split_sentences(text: str):
    text = re.sub(r'\s+', ' ', text)
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if len(s.strip()) > 20]

# ── Peringkasan IndoBERT ─────────────────────────────────────────────────────────
def summarize_text(text: str, top_k: int = 2, max_len: int = 128, batch_size: int = 16):
    sentences = split_sentences(text)
    if not sentences:
        return text[:300].strip()

    scores = []
    with torch.no_grad():
        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]

            enc = tokenizer(
                batch,
                max_length=max_len,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )

            input_ids      = enc["input_ids"].to(DEVICE)
            attention_mask = enc["attention_mask"].to(DEVICE)
            token_type_ids = enc.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.to(DEVICE)
            else:
                token_type_ids = torch.zeros_like(input_ids)

            logits = model(input_ids, attention_mask, token_type_ids)
            probs  = torch.softmax(logits, dim=1)[:, 1]
            scores.extend(probs.cpu().numpy())

    top_k   = min(top_k, len(sentences))
    indices = sorted(np.argsort(scores)[-top_k:])
    return ". ".join(sentences[i] for i in indices) + "."

# ── Deteksi Struktur (lebih akurat) ──────────────────────────────────────────────
BAB_RE = re.compile(
    r'^\s*(?:BAB|Bab|CHAPTER)\s+([IVXLCDM]+|\d+)\b[^\n]*',
    re.MULTILINE
)

# Penanda heading: "A."  "B."  "1."  "2."  "1.1"  "2.3.1"
HEAD_RE = re.compile(
    r'^[ \t]*(?P<mark>[A-Z]\.|\d+\.\d+(?:\.\d+)*|\d+\.)[ \t]+(?P<title>\S[^\n]*)$',
    re.MULTILINE
)

# kata fungsi yang boleh huruf kecil pada judul Title Case
FUNCTION_WORDS = {
    "di", "ke", "dari", "dan", "atau", "yang", "untuk", "dengan", "pada",
    "dalam", "atas", "oleh", "sebagai", "serta", "akan", "ini", "itu",
    "para", "secara", "agar", "bagi", "tanpa", "antara", "melalui",
    "terhadap", "kepada", "adalah", "ialah", "yaitu", "si",
}

# judul yang berakhiran kata ini hampir pasti pecahan kalimat, bukan heading
TRAILING_STOP = {
    "oleh", "dan", "atau", "yang", "untuk", "dengan", "pada", "dari", "ke", "di",
    "dalam", "sebagai", "serta", "adalah", "ialah", "atas", "bagi", "kepada",
    "terhadap", "antara", "akan", "agar", "tentang", "ini", "itu", "para",
    "secara", "sebuah", "suatu", "maka", "karena", "jika", "apabila", "ialah",
    "menjadi", "yaitu", "dapat", "telah", "sudah", "harus", "tidak", "bukan",
}


def is_toc_like(text: str) -> bool:
    """Daftar isi/indeks: padat titik-titik penuntun (leader dots).

    Hanya membuang potongan PENDEK yang padat titik (ciri daftar isi),
    atau yang rasio titiknya ekstrem. Bab utuh yang panjang—meski memuat
    beberapa garis titik untuk lembar aktivitas—tidak dibuang.
    """
    words = len(text.split())
    if words == 0:
        return True
    leaders = len(re.findall(r'\.{4,}', text))
    if words < 500 and leaders >= 4:       # potongan daftar isi
        return True
    if leaders / words > 0.05:             # rasio titik ekstrem
        return True
    return False


def is_heading_title(title: str) -> bool:
    """Judul heading vs kalimat biasa.

    Aturan: tidak diakhiri tanda baca kalimat, tidak mengandung titik penuntun,
    panjang wajar, dan mayoritas kata isi berhuruf kapital (Title Case).
    """
    t = title.strip()
    if not t:
        return False
    if t[-1] in '.,;:-–—':                 # akhiran kalimat / kata terpotong
        return False
    if re.search(r'\.{3,}', t):            # baris daftar isi ("Judul ..... 55")
        return False

    words = t.split()
    if not (1 <= len(words) <= 12):
        return False

    # judul tidak boleh diakhiri kata sambung/depan (ciri kalimat: "...dipimpin oleh")
    last = words[-1].lower().strip('.,;:()"\'')
    if last in TRAILING_STOP:
        return False

    content = [w for w in words if w.lower().strip('()"\'') not in FUNCTION_WORDS]
    if not content:
        return False

    capitalized = sum(1 for w in content if w[:1].isupper())
    return capitalized / len(content) >= 0.6


def _classify(mark: str, title: str):
    """Kembalikan level heading (1=sub bab huruf, 2=poin angka) atau None bila ditolak."""
    if not is_heading_title(title):
        return None
    if mark[0].isdigit():
        first = int(mark.rstrip('.').split('.')[0])
        if first >= 50:                    # tahun / nomor besar (mis. 1945) → bukan heading
            return None
        return 2
    return 1


def _nid(counter):
    counter[0] += 1
    return f"n{counter[0]}"


def build_chapter_nodes(chapter_content: str, counter, nodes: dict):
    """Pecah isi sebuah bab menjadi (intro, daftar sub bab berisi poin).

    Penyaringan urutan:
      - Sub bab huruf hanya diterima bila membentuk deret A, B, C, D, …
        (inisial nama seperti "R.", "H.", "M." akan keluar barisan → ditolak).
      - Poin angka hanya diterima bila berurutan 1, 2, 3, … di dalam sub bab-nya
        (daftar nama bernomor yang acak akan gugur).
    """
    # 1) kumpulkan kandidat heading yang lolos uji judul
    cands = []
    for m in HEAD_RE.finditer(chapter_content):
        mark  = m.group('mark')
        title = m.group('title').strip()
        level = _classify(mark, title)
        if level is None:
            continue
        clean = re.sub(r'\s+', ' ', title)
        cands.append({
            "start": m.start(), "bstart": m.end(),
            "mark": mark, "level": level,
            "title": f"{mark} {clean}".strip(),
        })

    # 2) saring berdasarkan urutan
    heads = []
    expected_letter = 'A'
    expected_num = 1
    for c in cands:
        if c["level"] == 1:                      # sub bab huruf
            letter = c["mark"][0]
            if letter == expected_letter:
                heads.append(c)
                expected_letter = chr(ord(expected_letter) + 1)
                expected_num = 1                 # reset hitungan poin
            # huruf di luar urutan (inisial) diabaikan
        else:                                    # poin angka
            num = int(c["mark"].rstrip('.').split('.')[0])
            if num == expected_num:
                heads.append(c)
                expected_num += 1
            # nomor di luar urutan (daftar nama) diabaikan

    n = len(heads)
    if n == 0:
        return chapter_content.strip(), []

    for i, h in enumerate(heads):
        h["bend"] = heads[i + 1]["start"] if i + 1 < n else len(chapter_content)

    # rentang penuh sub bab (huruf) = sampai sub bab huruf berikutnya, termasuk poin di bawahnya
    for i, h in enumerate(heads):
        if h["level"] == 1:
            j = i + 1
            while j < n and heads[j]["level"] != 1:
                j += 1
            h["span_end"] = heads[j]["start"] if j < n else len(chapter_content)

    intro = chapter_content[:heads[0]["start"]].strip()

    subs, cur = [], None
    for h in heads:
        if h["level"] == 1:
            content = chapter_content[h["bstart"]:h["span_end"]].strip()
            if len(content.split()) < 15:        # cadangan: lewati sub bab kosong
                continue
            node_id = _nid(counter)
            node = {"id": node_id, "title": h["title"],
                    "word_count": len(content.split()), "points": []}
            nodes[node_id] = content
            subs.append(node)
            cur = node
        else:
            content = chapter_content[h["bstart"]:h["bend"]].strip()
            if len(content.split()) < 15:        # cadangan: lewati poin kosong
                continue
            node_id = _nid(counter)
            node = {"id": node_id, "title": h["title"],
                    "word_count": len(content.split())}
            nodes[node_id] = content
            if cur is not None:
                cur["points"].append(node)
            else:
                node["points"] = []
                subs.append(node)
                cur = node

    return intro, subs


def build_structure(text: str):
    """Bangun pohon: bab → sub bab → poin. Kembalikan (chapters, nodes_map)."""
    text = clean_text(text)
    counter = [0]
    nodes = {}

    matches = list(BAB_RE.finditer(text))

    raw = []
    if not matches:
        raw = [{"title": "Dokumen", "content": text}]
    else:
        pre = text[:matches[0].start()].strip()
        if len(pre.split()) > 30 and not is_toc_like(pre):
            raw.append({"title": "Pendahuluan", "content": pre})
        for i, m in enumerate(matches):
            start = m.end()
            end   = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            title = re.sub(r'\s+', ' ', m.group(0)).strip()
            raw.append({"title": title, "content": text[start:end].strip()})

    # gabung bab berjudul sama (header berulang antar halaman)
    merged, order = {}, []
    for seg in raw:
        k = seg["title"].lower()
        if k not in merged:
            merged[k] = seg
            order.append(k)
        else:
            merged[k]["content"] += " " + seg["content"]

    chapters = []
    print(f"[STRUKTUR] {len(matches)} heading BAB terdeteksi oleh regex:")
    for k in order:
        seg = merged[k]
        content = seg["content"]
        wc = len(content.split())
        if wc < 40:
            print(f"  [SKIP] {seg['title'][:60]!r}  (terlalu pendek: {wc} kata)")
            continue
        if is_toc_like(content):
            print(f"  [SKIP] {seg['title'][:60]!r}  (mirip daftar isi)")
            continue

        intro, subs = build_chapter_nodes(content, counter, nodes)
        print(f"  [PAKAI] {seg['title'][:60]!r}  ({wc} kata, {len(subs)} sub bab)")
        cid = _nid(counter)

        if not subs:
            nodes[cid] = content
            has_intro = True
            intro_words = len(content.split())
        elif len(intro.split()) >= 25 and not is_toc_like(intro):
            nodes[cid] = intro
            has_intro = True
            intro_words = len(intro.split())
        else:
            has_intro = False
            intro_words = 0

        chapters.append({
            "id": cid,
            "title": seg["title"],
            "word_count": len(content.split()),
            "intro_words": intro_words,
            "has_intro": has_intro,
            "sub_chapters": subs,
        })

    if not chapters:
        cid = _nid(counter)
        nodes[cid] = text
        chapters = [{"id": cid, "title": "Dokumen",
                     "word_count": len(text.split()),
                     "intro_words": len(text.split()),
                     "has_intro": True, "sub_chapters": []}]

    return chapters, nodes

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """Langkah 1: ekstrak & deteksi struktur (tanpa meringkas)."""
    raw = await file.read()

    if file.filename.lower().endswith(".pdf"):
        text = extract_pdf(raw)
    else:
        text = raw.decode("utf-8", errors="ignore")

    if len(text.strip()) < 50:
        return JSONResponse(
            {"error": "Teks terlalu pendek atau PDF gagal diekstrak (cek PyMuPDF)."},
            status_code=400,
        )

    chapters, nodes = build_structure(text)
    doc_id = uuid.uuid4().hex[:12]
    cache_put(doc_id, nodes)

    return JSONResponse({
        "doc_id": doc_id,
        "filename": file.filename,
        "total_chapters": len(chapters),
        "total_subchapters": sum(len(c["sub_chapters"]) for c in chapters),
        "chapters": chapters,
    })

@app.post("/summarize")
async def summarize_endpoint(payload: dict = Body(...)):
    """Langkah 2: ringkas hanya bagian yang dipilih user."""
    if model is None:
        return JSONResponse({"error": "Model belum siap"}, status_code=503)

    doc_id = payload.get("doc_id")
    ids    = payload.get("ids", [])
    top_k  = int(payload.get("top_k", 2))

    nodes = DOC_CACHE.get(doc_id)
    if nodes is None:
        return JSONResponse(
            {"error": "Sesi dokumen sudah kedaluwarsa. Silakan analisis ulang."},
            status_code=410,
        )
    if not ids:
        return JSONResponse({"error": "Tidak ada bagian yang dipilih."}, status_code=400)

    summaries = {}
    for nid in ids:
        content = nodes.get(nid)
        if not content:
            continue
        summaries[nid] = summarize_text(content, top_k=top_k)

    return JSONResponse({"summaries": summaries})

@app.get("/status")
async def status():
    return {
        "model_loaded": model is not None,
        "fine_tuned": os.path.exists(PT_PATH),
        "device": str(DEVICE),
    }

# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)