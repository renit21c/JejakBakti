import argparse
import base64
import binascii
import csv
import hashlib
import json
import re
import secrets
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from functools import lru_cache, partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CORPUS_PREDICTIONS = ROOT / "models" / "corpus_predictions.jsonl"
CORPUS_MODELS = ROOT / "models" / "corpus_models.joblib"
INDOBERT_DEFAULT = ROOT / "models" / "indobert_web"
TOPICS = {
    "ekonomi_umkm": "Ekonomi & UMKM",
    "kesehatan_masyarakat": "Kesehatan Masyarakat",
    "pemberdayaan_sosial": "Pemberdayaan Sosial",
    "pendidikan_literasi": "Pendidikan & Literasi",
    "pariwisata_budaya": "Pariwisata & Budaya",
    "pertanian_pangan": "Pertanian & Pangan",
    "lingkungan": "Lingkungan",
    "teknologi_digital": "Teknologi Digital",
    "lainnya": "Lainnya",
}
PDF_LIMIT = 10 * 1024 * 1024
BODY_LIMIT = 4 * ((PDF_LIMIT + 2) // 3) + 128 * 1024
PAGE_SIZE = 12
PDF_LOCATION_HEADINGS = re.compile(
    r"^[ \t]*(?:(?:bab[ \t]+)?(?:\d+(?:\.\d+)*|[IVX]+|[A-Z])[.)]?[ \t]+)?"
    r"(?P<section>metod(?:e|ologi)(?:[ \t]+(?:dan pelaksanaan|pelaksanaan(?: kegiatan)?|kegiatan pengabdian|kegiatan|pengabdian|penelitian))?"
    r"|pelaksanaan(?:[ \t]+(?:kegiatan|program|pengabdian))?|tahapan pelaksanaan|prosedur pelaksanaan"
    r"|lokasi(?:[ \t]+(?:dan waktu[ \t]+)?(?:kegiatan|pelaksanaan))?|(?:materials and )?methods?"
    r"|implementation(?:[ \t]+(?:methods?|of[ \t]+(?:the[ \t]+)?program))?"
    r"|abstrak|abstract|pendahuluan|introduction|latar belakang|hasil(?: dan pembahasan)?|results(?: and discussion)?"
    r"|pembahasan|discussion|kesimpulan(?: dan saran)?|simpulan|conclusions?|daftar pustaka|references"
    r"|ucapan terima kasih|lampiran)(?:[ \t]*:[ \t]*|[ \t]*\.?[ \t]*$)",
    re.I | re.M,
)
PDF_ACTIVITY_SECTION = re.compile(r"^(?:metod|pelaksanaan|tahapan|prosedur|lokasi|materials|method|implementation)", re.I)
ACTIVITY_WORDS = re.compile(
    r"\b(?:kegiatan|pengabdian|pelatihan|pendampingan|penyuluhan|sosialisasi|intervensi|program|"
    r"lokasi|tempat|bertempat|dilaksanakan|berlangsung|conducted|held|took place)\b"
)
PLACE_START = re.compile(r"\b(?:di|in|at)\s+(?:(?:wilayah|area)\s+)?")
QUALIFIED_PLACE = re.compile(r"\b(?:kecamatan|kec|subdistrict|kabupaten|kota|provinsi)\s+")
_model_lock = Lock()
_ocr_lock = Lock()
_journal_model = None


class DuplicatePDF(ValueError):
    pass


def normalize(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        yield from csv.DictReader(source)


def region_name(name):
    words = normalize(name)
    return re.sub(
        r"^(?:provinsi|province of|kabupaten|kota|kecamatan|kec) | (?:province|regency|city|subdistrict|district)$",
        "", words,
    )


@lru_cache(maxsize=1)
def regions():
    provinces = {}
    districts = defaultdict(list)
    subdistricts = defaultdict(list)
    aliases = [defaultdict(set) for _ in range(3)]
    pattern = re.compile(r"\('([\d.]+)','((?:[^']|'')*)'\)")
    with (DATA / "reference" / "wilayah.sql").open(encoding="utf-8-sig") as source:
        for line in source:
            for code, name in pattern.findall(line):
                depth = code.count(".")
                name = name.replace("''", "'")
                if depth == 0:
                    provinces[code] = name
                elif depth == 1:
                    districts[code[:2]].append({"code": code, "name": name})
                elif depth == 2:
                    subdistricts[code.rsplit(".", 1)[0]].append({"code": code, "name": name})
                if depth <= 2:
                    for alias in {normalize(name), region_name(name)}:
                        aliases[depth][alias].add(code)
    for names, code in [
        (["jakarta", "dki jakarta", "south jakarta", "west jakarta"], "31"),
        (["yogyakarta", "di yogyakarta", "d i yogyakarta", "diy"], "34"),
        (["babel", "bangka belitung"], "19"),
        (["ntb"], "52"), (["ntt"], "53"),
    ]:
        for name in names:
            aliases[0][name] = {code}
    for items in [*districts.values(), *subdistricts.values()]:
        items.sort(key=lambda item: item["name"])
    return provinces, dict(districts), dict(subdistricts), aliases


def code_prefix(code, level):
    return ".".join(code.split(".")[:level])


def common_region(codes):
    codes = set(codes)
    for level in (3, 2, 1):
        prefixes = {code_prefix(code, level) for code in codes}
        if len(prefixes) == 1:
            return prefixes.pop()
    return ""


def is_region_within(code, parent):
    return code == parent or code.startswith(parent + ".")


def resolve_regions(groups):
    choices = set()
    for group in groups:
        if not choices:
            choices = group
            continue
        choices = {
            max(first, second, key=len) for first in choices for second in group
            if is_region_within(first, second) or is_region_within(second, first)
        }
        if not choices:
            return ""
    return common_region(choices)


@lru_cache(maxsize=1)
def region_labels():
    provinces, districts, subdistricts, _ = regions()
    return {
        **provinces,
        **{item["code"]: item["name"] for items in districts.values() for item in items},
        **{item["code"]: f'Kecamatan {item["name"]}' for items in subdistricts.values() for item in items},
    }


def location_label(code):
    labels = region_labels()
    return ", ".join(labels[part] for level in range(code.count(".") + 1, 0, -1)
                     if (part := code_prefix(code, level)) in labels)


def exact_location(location):
    _, _, _, aliases = regions()
    groups = []
    for part in re.split(r"[,|]", location):
        name = normalize(part)
        if name.startswith(("provinsi ", "province of ")) or name.endswith(" province"):
            levels = aliases[:1]
        elif name.startswith(("kabupaten ", "kota ")) or name.endswith((" regency", " city")):
            levels = aliases[1:2]
        elif name.startswith(("kecamatan ", "kec ")) or name.endswith(" subdistrict"):
            levels = aliases[2:]
        else:
            levels = aliases
        matches = set().union(*(level.get(name, set()) for level in levels))
        if not matches:
            stripped = region_name(name)
            matches = set().union(*(level.get(stripped, set()) for level in levels))
        if matches:
            groups.append(matches)
    if not groups:
        return phrase_region(normalize(location).removeprefix("di "))
    return resolve_regions(groups)


def valid_url(value):
    if any(character.isspace() for character in value):
        return False
    url = urlsplit(value)
    return url.scheme in {"http", "https"} and bool(url.hostname)


@lru_cache(maxsize=1)
def location_patterns():
    provinces, districts, _, aliases = regions()
    candidates = defaultdict(set)
    for code, name in provinces.items():
        candidates[normalize(name)].add(code)
        candidates[f"provinsi {normalize(name)}"].add(code)
    for name in ("jakarta", "dki jakarta", "yogyakarta", "ntb", "ntt"):
        candidates[name].update(aliases[0][name])
    for items in districts.values():
        for item in items:
            name = normalize(item["name"])
            if name.startswith(("kabupaten ", "kota ")):
                candidates[name].add(item["code"])
                short = re.sub(r"^(?:adm|administrasi) ", "", region_name(name))
                if len(short) >= 4:
                    candidates[short].add(item["code"])
                    candidates[name.split()[0] + " " + short].add(item["code"])

    def alternatives(names):
        return "|".join(map(re.escape, sorted(filter(None, names), key=lambda name: (-len(name), name))))

    places = re.compile(
        rf"(?:(?:kecamatan|kec|subdistrict) (?P<subdistrict>{alternatives(aliases[2])})|"
        rf"(?P<area>{alternatives(candidates)}))\b"
    )
    return candidates, aliases[2], places


def phrase_region(text, start=0):
    areas, subdistricts, pattern = location_patterns()
    match = pattern.match(text, start)
    if not match and re.match(r"(?:desa|kelurahan|dusun|kecamatan|kec) ", text[start:]):
        # A village or unknown subdistrict can precede a known parent.
        end = start
        for _ in range(8):
            space = text.find(" ", end)
            if space < 0:
                break
            end = space + 1
            match = pattern.match(text, end)
            if match:
                break
    groups = []
    while match:
        groups.append(subdistricts[match["subdistrict"]] if match["subdistrict"] else areas[match["area"]])
        match = pattern.match(text, match.end() + 1)
    return resolve_regions(groups)


def location_sentences(text):
    text = re.sub(r"\bkec\.(?=\s)", "kec", text, flags=re.I)
    return (normalize(sentence) for sentence in re.split(r"(?<=[.!?;])\s+|\n[ \t]*\n", text))


def activity_locations(text, *, require_activity):
    evidence = set()
    for sentence in location_sentences(text):
        if require_activity and not ACTIVITY_WORDS.search(sentence):
            continue
        codes = {code for start in PLACE_START.finditer(sentence)
                 if (code := phrase_region(sentence, start.end()))}
        if not codes:
            qualified = {code for start in QUALIFIED_PLACE.finditer(sentence)
                         if (code := phrase_region(sentence, start.start()))}
            codes = {code for code in qualified if not any(
                other != code and is_region_within(other, code) for other in qualified
            )}
        evidence.update(codes)
    return evidence


def refine_location(primary, secondary):
    if not primary or (secondary and is_region_within(secondary, primary)):
        return secondary
    return primary


def infer_location(title, abstract):
    title_evidence = common_region(activity_locations(title, require_activity=False))
    if title_evidence.count(".") == 2:
        return title_evidence
    abstract_evidence = common_region(activity_locations(abstract[:8000], require_activity=True))
    return refine_location(title_evidence, abstract_evidence)


def infer_pdf_section_location(text):
    headings = list(PDF_LOCATION_HEADINGS.finditer(text))
    evidence = set()
    for index, heading in enumerate(headings):
        if not PDF_ACTIVITY_SECTION.match(heading["section"]):
            continue
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        section = text[heading.end():end]
        evidence.update(activity_locations(section, require_activity=True))
        if heading["section"].casefold().startswith("lokasi"):
            first_line = next((line.strip() for line in section.splitlines() if line.strip()), "")
            if code := exact_location(first_line):
                evidence.add(code)
    return common_region(evidence)


@lru_cache(maxsize=1)
def reference_journals(indobert_dir=None):
    annotations = {row["document_id"]: row for row in read_csv(DATA / "annotation" / "anotasi_sheet.csv")}
    predictions = {}
    if CORPUS_PREDICTIONS.is_file():
        with CORPUS_PREDICTIONS.open(encoding="utf-8") as stream:
            predictions = {row["id"]: row for row in map(json.loads, stream)}
    indobert_topics = {}
    if indobert_dir is not None:
        with (indobert_dir / "corpus_topics.jsonl").open(encoding="utf-8") as stream:
            indobert_topics = {row["id"]: row["topic"] for row in map(json.loads, stream)}
    journals = []
    for row in read_csv(DATA / "clean" / "documents_clean.csv"):
        article_id = row["document_id"]
        annotation = annotations.get(article_id)
        prediction = predictions.get(article_id)
        title = row["title"]
        abstract = row["document_text"]
        source, relevance, topic = "corpus", "recorded", ""
        review = None
        topic_model = ""
        provinces, location, location_source = [], "", ""
        if annotation and annotation["relevan"] in {"0", "1"}:
            source = "dataset"
            relevance = "relevant" if annotation["relevan"] == "1" else "irrelevant"
            topic = annotation["bidang_utama"] if relevance == "relevant" else ""
            if relevance == "relevant":
                annotated = [exact_location(part) for part in annotation["lokasi"].split("|")]
                provinces = sorted({code[:2] for code in annotated if code})
                location = " · ".join(dict.fromkeys(location_label(code) for code in annotated if code))
                if not location:
                    location = annotation["lokasi"].replace(" | ", " · ")
            location_source = "annotated" if provinces else ""
        elif prediction:
            source = "prediction"
            relevance, topic = prediction["relevance"], prediction["topic"]
            if relevance == "review":
                relevance = "recorded"
            if relevance == "relevant" and article_id in indobert_topics:
                topic = indobert_topics[article_id]
                topic_model = "IndoBERT"
            if relevance != "recorded" and prediction.get("review_reason"):
                review = {
                    "reason": prediction["review_reason"], "evidence": prediction["evidence"],
                }
        if relevance != "irrelevant" and not provinces:
            if code := infer_location(title, abstract):
                provinces, location, location_source = [code[:2]], location_label(code), "inferred"
        raw_year = row["publication_year"].strip()
        year = int(raw_year) if re.fullmatch(r"\d{4}", raw_year) else None
        url = (annotation["url"] if annotation else row["url"]).strip()
        try:
            url = url if valid_url(url) else ""
        except ValueError:
            url = ""
        journals.append({
            "id": article_id, "title": title, "topic": topic if topic in TOPICS else "",
            "institution": row["institution"].strip(), "year": year, "provinces": provinces,
            "location": location, "locationSource": location_source, "abstract": abstract,
            "url": url, "has_pdf": False, "source": source, "relevance": relevance,
            "review": review, "topicModel": topic_model,
        })
    return journals


def init_db(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            CREATE TABLE IF NOT EXISTS journals (
                id INTEGER PRIMARY KEY, title TEXT NOT NULL, title_key TEXT NOT NULL,
                topic TEXT NOT NULL, institution TEXT NOT NULL, institution_key TEXT NOT NULL,
                year INTEGER NOT NULL, province TEXT NOT NULL, district TEXT NOT NULL,
                abstract TEXT NOT NULL, url TEXT NOT NULL, pdf BLOB,
                has_pdf INTEGER GENERATED ALWAYS AS (pdf IS NOT NULL) VIRTUAL,
                UNIQUE(title_key, institution_key, year, province, district)
            )
        """)
        columns = {row[1] for row in db.execute("PRAGMA table_xinfo(journals)")}
        for name, definition in {
            "relevance": "TEXT NOT NULL DEFAULT 'relevant'",
            "location_source": "TEXT NOT NULL DEFAULT 'submitted'",
            "topic_model": "TEXT NOT NULL DEFAULT ''",
            "keywords": "TEXT NOT NULL DEFAULT ''",
            "pdf_hash": "TEXT",
            "deleted": "INTEGER NOT NULL DEFAULT 0",
            "subdistrict": "TEXT NOT NULL DEFAULT ''",
        }.items():
            if name not in columns:
                db.execute(f"ALTER TABLE journals ADD COLUMN {name} {definition}")
        db.execute("CREATE UNIQUE INDEX IF NOT EXISTS journals_pdf_hash ON journals (pdf_hash) WHERE pdf_hash IS NOT NULL")


def saved_journals(db):
    rows = db.execute("""
        SELECT id, title, topic, institution, year, province, district, subdistrict, abstract,
               url, has_pdf, location_source, topic_model, keywords
        FROM journals WHERE deleted = 0 ORDER BY id DESC
    """)
    return [
        {
            "id": article_id, "title": title, "topic": topic, "institution": institution,
            "year": year or None, "provinces": [province] if province else [],
            "abstract": abstract, "url": url, "keywords": keywords,
            "location": location_label(subdistrict or district or province),
            "has_pdf": bool(has_pdf), "source": "institution", "relevance": "relevant",
            "locationSource": location_source, "topicModel": topic_model,
            "editableLocation": {"province": province, "district": district, "subdistrict": subdistrict},
        }
        for article_id, title, topic, institution, year, province, district, subdistrict,
        abstract, url, has_pdf, location_source, topic_model, keywords in rows
    ]


def dashboard(journals, query):
    def value(key):
        return query.get(key, [""])[0].strip()

    provinces, _, _, _ = regions()
    search = normalize(value("q"))
    year, topic, province = value("year"), value("topic"), value("province")
    institution, source = normalize(value("institution")), value("source")
    relevance_filter = value("relevance")
    topic_counts, province_counts = Counter(), Counter()
    inferred_counts = Counter()
    province_topics = defaultdict(Counter)
    matched = []
    mapped = unmapped = relevant = 0
    for journal in journals:
        if year and str(journal["year"]) != year:
            continue
        if topic and journal["topic"] != topic:
            continue
        if institution and normalize(journal["institution"]) != institution:
            continue
        if source and journal["source"] != source:
            continue
        if relevance_filter and journal["relevance"] != relevance_filter:
            continue
        if search:
            fields = [journal["title"], journal["institution"], journal["location"], TOPICS.get(journal["topic"], "")]
            if journal["source"] == "institution":
                fields.extend((journal["abstract"], journal.get("keywords", ""), journal["url"]))
            if search not in normalize(" ".join(fields)):
                continue
        province_counts.update(journal["provinces"])
        if journal["locationSource"] == "inferred":
            inferred_counts.update(journal["provinces"])
        if journal["topic"]:
            for code in journal["provinces"]:
                province_topics[code][journal["topic"]] += 1
        if province and province not in journal["provinces"]:
            continue
        if journal["topic"]:
            topic_counts[journal["topic"]] += 1
        if journal["relevance"] == "relevant":
            relevant += 1
        if journal["relevance"] != "irrelevant":
            mapped += bool(journal["provinces"])
            unmapped += not journal["provinces"]
        matched.append(journal)

    try:
        page = max(1, int(value("page") or 1))
    except ValueError:
        page = 1
    pages = max(1, (len(matched) + PAGE_SIZE - 1) // PAGE_SIZE)
    page = min(page, pages)
    start = (page - 1) * PAGE_SIZE
    result = {
        "total": len(matched), "relevant": relevant, "mapped": mapped, "unmapped": unmapped, "topics": topic_counts,
        "inferredProvinces": inferred_counts,
        "provinces": province_counts, "provinceTopics": province_topics,
        "covered": int(province in province_counts) if province else len(province_counts),
        "provinceTotal": len(provinces), "page": page, "pages": pages,
        "journals": matched[start:start + PAGE_SIZE],
    }
    if value("facets") != "0":
        result["years"] = sorted({row["year"] for row in journals if row["year"]}, reverse=True)
        result["institutions"] = sorted({
            normalize(row["institution"]): row["institution"]
            for row in reversed(journals) if row["institution"]
        }.values(), key=str.casefold)
    return result


def validate_location(province, district, subdistrict=""):
    provinces, districts, subdistricts, _ = regions()
    if not isinstance(province, str) or province not in provinces:
        raise ValueError("Pilih provinsi kegiatan sesuai daftar.")
    if not isinstance(district, str) or (district and district not in {
        item["code"] for item in districts.get(province, [])
    }):
        raise ValueError("Kabupaten/kota harus berada di provinsi yang dipilih.")
    if not isinstance(subdistrict, str) or (subdistrict and subdistrict not in {
        item["code"] for item in subdistricts.get(district, [])
    }):
        raise ValueError("Kecamatan harus berada di kabupaten/kota yang dipilih.")


def update_journal_location(db, article_id, data):
    if not isinstance(data, dict):
        raise ValueError("Lokasi jurnal tidak valid.")
    province, district = data.get("province"), data.get("district", "")
    subdistrict = data.get("subdistrict", "")
    validate_location(province, district, subdistrict)
    with db:
        row = db.execute("""
            UPDATE journals SET province = ?, district = ?, subdistrict = ?, location_source = 'submitted'
            WHERE id = ? AND deleted = 0
        """, (province, district, subdistrict, article_id))
    return bool(row.rowcount)


def delete_journal(db, article_id):
    # Keep the ID reserved so a stale catalog view cannot edit or delete a later upload.
    with db:
        row = db.execute("""
            UPDATE journals
            SET deleted = 1, title = '', title_key = 'deleted:' || id, topic = '',
                institution = '', institution_key = '', year = 0, province = '', district = '', subdistrict = '',
                abstract = '', url = '', pdf = NULL, pdf_hash = NULL, keywords = '',
                relevance = '', location_source = '', topic_model = ''
            WHERE id = ? AND deleted = 0
        """, (article_id,))
    return bool(row.rowcount)


def add_journal(db, data):
    if not isinstance(data, dict):
        raise ValueError("Data jurnal tidak valid.")

    def field(key, limit, label, required=False):
        value = data.get(key, "")
        if not isinstance(value, str) or len(value) > limit or "\x00" in value:
            raise ValueError(f"{label} melebihi batas atau tidak valid.")
        value = value.strip()
        if required and not value:
            raise ValueError(f"{label} wajib diisi.")
        return value

    title = field("title", 350, "Judul", True)
    institution = field("institution", 180, "Institusi", True)
    topic = field("topic", 50, "Topik", True)
    province = field("province", 2, "Provinsi", True)
    district = field("district", 5, "Kabupaten/kota")
    subdistrict = field("subdistrict", 8, "Kecamatan")
    year = field("year", 4, "Tahun terbit", True)
    abstract = field("abstract", 8000, "Abstrak")
    url = field("url", 1000, "Tautan")
    attachment = field("pdf", BODY_LIMIT, "PDF")
    if not normalize(title) or not normalize(institution):
        raise ValueError("Judul dan institusi harus berisi huruf atau angka.")
    if topic not in TOPICS:
        raise ValueError("Pilih topik sesuai daftar.")
    validate_location(province, district, subdistrict)
    if not re.fullmatch(r"[0-9]{4}", year) or int(year) < 1900:
        raise ValueError("Tahun terbit harus terdiri dari empat digit (mulai 1900).")
    if url and not valid_url(url):
        raise ValueError("Tautan harus menggunakan HTTP atau HTTPS.")
    pdf = None
    if attachment:
        try:
            pdf = base64.b64decode(attachment, validate=True)
        except binascii.Error as error:
            raise ValueError("Lampiran PDF tidak valid.") from error
        if len(pdf) > PDF_LIMIT or not pdf.startswith(b"%PDF-"):
            raise ValueError("Lampiran yang diterima berformat PDF dengan ukuran maksimal 10 MB.")
    return insert_journal(db, {
        "title": title, "topic": topic, "institution": institution, "year": int(year),
        "province": province, "district": district, "subdistrict": subdistrict, "abstract": abstract, "url": url,
    }, pdf)


def insert_journal(db, journal, pdf, *, relevance="relevant", location_source="submitted", topic_model=""):
    title, institution = journal["title"], journal["institution"]
    digest = hashlib.sha256(pdf).hexdigest() if pdf is not None else None
    with db:
        if digest:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("""
                SELECT 1 FROM journals WHERE pdf_hash = ? OR (pdf_hash IS NULL AND pdf = ?)
            """, (digest, pdf)).fetchone():
                raise DuplicatePDF("File PDF ini sudah ada di katalog.")
        row = db.execute("""
            INSERT INTO journals (title, title_key, topic, institution, institution_key,
                                  year, province, district, subdistrict, abstract, url, pdf, relevance,
                                  location_source, topic_model, keywords, pdf_hash)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (title, normalize(title), journal["topic"], institution, normalize(institution),
              journal["year"] or 0, journal["province"], journal["district"], journal.get("subdistrict", ""), journal["abstract"],
              journal["url"], pdf, relevance, location_source, topic_model, journal.get("keywords", ""), digest))
        return row.lastrowid


@lru_cache(maxsize=1)
def indobert_topic_model(path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    manifest = json.loads((path / "cim_web.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, local_files_only=True, use_safetensors=True,
    ).eval()
    if set(model.config.id2label.values()) != (set(TOPICS) - {"teknologi_digital", "lainnya"}):
        raise ValueError("Checkpoint IndoBERT memiliki kelas topik yang berbeda.")

    def predict(title, abstract):
        inputs = tokenizer(title, abstract, max_length=manifest["max_tokens"],
                           truncation=True, return_tensors="pt")
        with torch.inference_mode():
            probabilities = model(**inputs).logits.softmax(-1)[0]
        score, category = probabilities.max(0)
        return model.config.id2label[category.item()] if score.item() >= manifest["min_topic_score"] else None

    return predict


def suggest_topic(data, indobert_dir=None):
    global _journal_model
    if not isinstance(data, dict):
        raise ValueError("Teks jurnal tidak valid.")
    title, abstract = data.get("title"), data.get("abstract", "")
    if not isinstance(title, str) or not normalize(title) or len(title) > 350:
        raise ValueError("Judul diperlukan untuk saran topik.")
    if not isinstance(abstract, str) or len(abstract) > 8000:
        raise ValueError("Abstrak melebihi batas 8.000 karakter atau tidak valid.")
    title, abstract = title.strip(), abstract.strip()
    with _model_lock:
        if indobert_dir is not None:
            classifier = indobert_topic_model(indobert_dir)
        elif _journal_model is None:
            if CORPUS_MODELS.is_file():
                import joblib
                from model_cpu import CORPUS_TOPIC_MIN, journal_predict

                _journal_model = partial(
                    journal_predict, joblib.load(CORPUS_MODELS),
                    topic_min=CORPUS_TOPIC_MIN,
                )
            else:
                from model_cpu import fit_journal_models
                from threadpoolctl import threadpool_limits

                with threadpool_limits(limits=1):
                    _journal_model = fit_journal_models(ROOT)
    if indobert_dir is not None:
        return {"topic": classifier(title, abstract), "relevant": True}
    return _journal_model(title, abstract, relevance_min=0)


@lru_cache(maxsize=1)
def ocr_reader():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR(intra_op_num_threads=2, inter_op_num_threads=2)


def ocr_pdf(pdf, start=0, stop=3):
    import numpy as np
    import pypdfium2 as pdfium

    pages = []
    with _ocr_lock, closing(pdfium.PdfDocument(pdf)) as document:
        for number in range(start, min(len(document), stop)):
            with closing(document[number]) as page:
                scale = min(2, 2100 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    pixels = np.asarray(bitmap.to_pil().convert("RGB"))[:, :, ::-1].copy()
            lines, _ = ocr_reader()(pixels)
            pages.append("\n".join(line[1] for line in lines or []))
    return "\n".join(pages)


def pdf_fields(pdf, filename):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(BytesIO(pdf))
        if reader.is_encrypted and not reader.decrypt(""):
            raise ValueError("PDF terkunci. Gunakan salinan PDF tanpa kata sandi.")
        metadata = reader.metadata
        pages = [page.extract_text()[:16000] for page in reader.pages[:4]]
    except (PyPdfError, EOFError, KeyError, TypeError, IndexError) as error:
        raise ValueError("Isi PDF tidak dapat dibaca. Periksa apakah filenya lengkap.") from error
    text = "\n".join(pages)
    scanned = len(normalize(text)) < 80
    if scanned:
        text = ocr_pdf(pdf)
        pages = [text]
    if len(normalize(text)) < 80:
        raise ValueError("Teks jurnal belum terbaca. Gunakan PDF dengan teks atau scan yang lebih jelas.")
    text = unicodedata.normalize("NFKC", text).replace("\x00", "")
    header = unicodedata.normalize("NFKC", pages[0]).replace("\x00", "")[:6500]
    abstract_heading = r"^\s*(?:abstrak|abstract)\b[ \t:—–.-]*"
    keywords_heading = r"^\s*(?:kata[ \t]+kunci|key[ \t]*words?)\s*[:—–.-]?\s*"
    abstract_sections = re.split(abstract_heading, text, maxsplit=2, flags=re.IGNORECASE | re.MULTILINE)
    article_head = re.split(abstract_heading, header, maxsplit=1, flags=re.IGNORECASE | re.MULTILINE)[0]

    def tidy(value, size):
        return " ".join(value.replace("\x00", "").split())[:size]

    def usable_title(value):
        words = normalize(value)
        return len(words.split()) >= 3 and not re.search(
            r"^(?:microsoft word|untitled|document|template|jurnal pengabdian masyarakat|editorial team)\b", words
        )

    explicit_title = re.search(r"^\s*(?:judul(?:\s+jurnal)?|title)\s*:\s*(.+)$", article_head, re.I | re.M)
    title = explicit_title[1] if explicit_title else str(metadata.title or "") if metadata else ""
    if not usable_title(title):
        title = ""
        for line in article_head.splitlines():
            line = line.strip()
            if not usable_title(line) or re.match(
                r"(?:jurnal\b|journal\b|vol\b|volume\b|issn\b|e-issn\b|doi\b|https?://|"
                r"universitas\b|institut\b|fakultas\b|program studi\b|politeknik\b|"
                r"published\b|diterbitkan\b|received\b|accepted\b|tahun\b|halaman\b|copyright\b)", line, re.I
            ):
                continue
            title = line
            break
    filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    title = tidy(title or re.sub(r"\.pdf$", "", filename, flags=re.I) or "Jurnal tanpa judul", 350)
    if not normalize(title):
        title = "Jurnal tanpa judul"
    affiliation = re.search(
        r"^[ \t]*(?:institusi|afiliasi|affiliation)\s*:\s*(.+)$", article_head, re.I | re.M
    ) or re.search(
        r"^\s*(?:\d+[.)]?\s*)?((?:universitas|institut|politeknik|sekolah tinggi|university)\s+[^\n@]+)",
        article_head, re.I | re.M,
    )
    published = re.search(
        r"(?:\b(?:tahun terbit|published(?: online)?|diterbitkan|publication date)\b[^\n\d]*(?:\d{1,2}[^\n]{0,20}?)?"
        r"|^\s*(?:vol\b|volume\b|edisi\b)[^\n]{0,110}?)(19\d{2}|20\d{2})\b", header, re.I | re.M
    )
    year = int(published[1]) if published and int(published[1]) <= date.today().year + 1 else None
    abstract = ""
    if len(abstract_sections) > 1:
        section = PDF_LOCATION_HEADINGS.search(abstract_sections[1])
        abstract_text = abstract_sections[1][:section.start()] if section else abstract_sections[1]
        abstract = tidy(re.split(keywords_heading, abstract_text, maxsplit=1, flags=re.I | re.M)[0], 8000)
    keywords = re.search(keywords_heading + r"([^\n]+)", text, re.I | re.M)
    doi = re.search(r"\b10\.\d{4,9}/[^\s<>\x00\"\u201c\u201d]+", header, re.I)

    location = re.search(r"^\s*lokasi kegiatan\s*:\s*(.+)$", text[:12000], re.I | re.M)
    code = exact_location(location[1]) if location else ""
    if code.count(".") < 2:
        code = refine_location(code, infer_location(title, abstract))
    if code.count(".") < 2:
        code = refine_location(code, infer_pdf_section_location(text))
    if code.count(".") < 2:
        try:
            if scanned:
                extra = ocr_pdf(pdf, start=3, stop=8)
            else:
                extra = "\n".join(page.extract_text()[:16000] for page in reader.pages[4:12])
        except (PyPdfError, EOFError, KeyError, TypeError, IndexError):
            extra = ""
        full_text = text + "\n" + unicodedata.normalize("NFKC", extra).replace("\x00", "")
        code = refine_location(code, infer_pdf_section_location(full_text))
    if not code and not abstract:
        body = "\n".join(text.splitlines()[len(article_head.splitlines()):]) or text
        code = infer_location(title, body)
    journal = {
        "title": title, "institution": tidy(affiliation[1], 180) if affiliation else "",
        "year": year, "abstract": abstract, "keywords": tidy(keywords[1], 500) if keywords else "",
        "url": "https://doi.org/" + doi[0].rstrip(".,;)") if doi else "",
        "province": code[:2], "district": code_prefix(code, 2) if "." in code else "",
        "subdistrict": code if code.count(".") == 2 else "",
    }
    return journal, abstract or tidy(text, 8000)


def index_pdf(database, pdf, filename, indobert_dir):
    if not pdf.startswith(b"%PDF-"):
        raise ValueError("Pilih file berformat PDF.")
    journal, model_text = pdf_fields(pdf, filename)
    decision = suggest_topic({"title": journal["title"], "abstract": model_text}, indobert_dir)
    journal["topic"] = decision["topic"] or ""
    with closing(sqlite3.connect(database)) as db:
        article_id = insert_journal(
            db, journal, pdf, location_source="inferred" if journal["province"] else "",
            topic_model=("IndoBERT" if indobert_dir is not None else "CPU") if journal["topic"] else "",
        )
    return {"id": article_id, "title": journal["title"], "topic": journal["topic"],
            "mapped": bool(journal["province"]), "relevance": "relevant"}


class Handler(BaseHTTPRequestHandler):
    def send_data(self, body, content_type, status=200, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data, status=200):
        self.send_data(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8",
                       status, {"Cache-Control": "no-store"})

    def check_write_token(self):
        if self.headers.get("X-CIM-Token") == self.server.token:
            return True
        self.send_json({"error": "Sesi formulir sudah berubah. Muat ulang halaman."}, 403)
        return False

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/":
            self.send_data(self.server.html, "text/html; charset=utf-8")
        elif re.fullmatch(r"/fonts/poppins-(400|600|700)\.woff2", request.path):
            font = ROOT / request.path.lstrip("/")
            if font.is_file():
                self.send_data(font.read_bytes(), "font/woff2", headers={"Cache-Control": "public, max-age=86400"})
            else:
                self.send_json({"error": "Font tidak ditemukan."}, 404)
        elif request.path == "/provinces.geojson":
            self.send_data(self.server.geojson, "application/geo+json")
        elif request.path == "/api/options":
            provinces, districts, subdistricts, _ = regions()
            self.send_json({"provinces": provinces, "districts": districts, "subdistricts": subdistricts, "topics": TOPICS,
                            "token": self.server.token,
                            "topicModel": "IndoBERT" if self.server.indobert_dir is not None else "CPU"})
        elif request.path == "/api/dashboard":
            with closing(sqlite3.connect(self.server.database)) as db:
                journals = saved_journals(db) + reference_journals(self.server.indobert_dir)
            self.send_json(dashboard(journals, parse_qs(request.query)))
        elif match := re.fullmatch(r"/api/journals/([0-9]{1,18})/pdf", request.path):
            with closing(sqlite3.connect(self.server.database)) as db:
                row = db.execute("SELECT pdf FROM journals WHERE id = ? AND deleted = 0", (int(match[1]),)).fetchone()
            if row and row[0]:
                self.send_data(row[0], "application/pdf", headers={
                    "Content-Disposition": f'attachment; filename="jurnal-{match[1]}.pdf"',
                    "Cache-Control": "no-store",
                })
            else:
                self.send_json({"error": "PDF tidak ditemukan."}, 404)
        else:
            self.send_json({"error": "Halaman tidak ditemukan."}, 404)

    def do_DELETE(self):
        match = re.fullmatch(r"/api/journals/([0-9]{1,18})", self.path)
        if not match:
            self.send_json({"error": "Halaman tidak ditemukan."}, 404)
            return
        if not self.check_write_token():
            return
        with closing(sqlite3.connect(self.server.database)) as db:
            deleted = delete_journal(db, int(match[1]))
        if deleted:
            self.send_json({"deleted": True})
        else:
            self.send_json({"error": "Jurnal yang ditambahkan tidak ditemukan."}, 404)

    def do_POST(self):
        location = re.fullmatch(r"/api/journals/([0-9]{1,18})/location", self.path)
        if not location and self.path not in {"/api/journals", "/api/journals/pdf", "/api/suggestion"}:
            self.send_json({"error": "Halaman tidak ditemukan."}, 404)
            return
        if not self.check_write_token():
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limit = 1024 if location else {"/api/suggestion": 64 * 1024, "/api/journals/pdf": PDF_LIMIT}.get(self.path, BODY_LIMIT)
            if not 0 < length <= limit:
                self.send_json({"error": "Ukuran unggahan melebihi batas."}, 413)
                return
            raw = self.rfile.read(length)
            if self.path == "/api/journals/pdf":
                filename = unquote(self.headers.get("X-CIM-Filename", "")[:1800])
                self.send_json(index_pdf(self.server.database, raw, filename, self.server.indobert_dir), 201)
                return
            data = json.loads(raw)
            if self.path == "/api/suggestion":
                self.send_json(suggest_topic(data, self.server.indobert_dir))
                return
            with closing(sqlite3.connect(self.server.database)) as db:
                if location:
                    if update_journal_location(db, int(location[1]), data):
                        self.send_json({"saved": True})
                    else:
                        self.send_json({"error": "Jurnal yang ditambahkan tidak ditemukan."}, 404)
                    return
                add_journal(db, data)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json({"error": "Data jurnal tidak valid."}, 400)
        except DuplicatePDF as error:
            self.send_json({"error": str(error)}, 409)
        except ValueError as error:
            self.send_json({"error": str(error)}, 400)
        except sqlite3.IntegrityError:
            self.send_json({"error": "Jurnal dengan judul, institusi, tahun, dan lokasi ini sudah tersimpan."}, 409)
        except (ImportError, OSError) as error:
            self.log_error("%s", error)
            message = ("Pengindeks PDF belum tersedia. Formulir manual masih dapat digunakan."
                       if self.path == "/api/journals/pdf" else "Saran model belum tersedia. Topik dapat diisi manual.")
            self.send_json({"error": message}, 503)
        else:
            self.send_json({"saved": True}, 201)


def main():
    parser = argparse.ArgumentParser(description="Aplikasi lokal JejakBakti.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--db", type=Path, default=ROOT / "mapper.sqlite3")
    parser.add_argument("--indobert-dir", type=Path)
    args = parser.parse_args()
    database = args.db.resolve()
    if database == DATA or database.is_relative_to(DATA):
        parser.error("Database aplikasi harus berada di luar folder dataset.")
    indobert_dir = args.indobert_dir
    if indobert_dir is None and (INDOBERT_DEFAULT / "cim_web.json").is_file():
        indobert_dir = INDOBERT_DEFAULT
    if indobert_dir is not None:
        required = ("cim_web.json", "config.json", "model.safetensors", "tokenizer.json", "corpus_topics.jsonl")
        missing = [name for name in required if not (indobert_dir / name).is_file()]
        if missing:
            parser.error(f"Checkpoint IndoBERT belum lengkap ({', '.join(missing)}).")
    init_db(database)
    reference_journals(indobert_dir)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.database = database
        server.indobert_dir = indobert_dir
        server.html = (ROOT / "index.html").read_bytes()
        server.geojson = (ROOT / "provinces.geojson").read_bytes()
        server.token = secrets.token_urlsafe()
        print(f"JejakBakti: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
