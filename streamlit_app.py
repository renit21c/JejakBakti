"""Streamlit interface for JejakBakti."""
from base64 import b64encode
from html import escape
import hashlib
import hmac
import json
import os
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import Column, MetaData, String, Table, Text, create_engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import NullPool

import app as mapper


st.set_page_config(page_title="JejakBakti · Community Impact Mapper", layout="wide")

ROOT = Path(__file__).resolve().parent
TOPICS = mapper.TOPICS
PROVINCES, DISTRICTS, SUBDISTRICTS, _ = mapper.regions()


def setting(name, default=""):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


@st.cache_resource
def storage(database_url):
    if database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql+psycopg://", 1)
    if database_url.startswith("postgresql://"):
        database_url = database_url.replace("postgresql://", "postgresql+psycopg://", 1)
    options = {"poolclass": NullPool} if database_url.startswith("sqlite:") else {"pool_pre_ping": True}
    engine = create_engine(database_url, **options)
    schema = MetaData()
    journals = Table(
        "cim_metadata", schema,
        Column("id", String(40), primary_key=True),
        Column("digest", String(64), unique=True),
        Column("metadata", Text, nullable=False),
    )
    schema.create_all(engine)
    return engine, journals


MODEL_URL = "https://github.com/renit21c/JejakBakti/releases/download/indobert-v1/model.safetensors"
MODEL_SHA256 = "805f6f0cc868a155c7caec9ea9fa34cce533e815907032f941402c353900d34f"


def download_checkpoint(directory):
    digest = hashlib.sha256()
    with NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as temp:
        path = Path(temp.name)
    try:
        with urlopen(MODEL_URL, timeout=120) as response, path.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != MODEL_SHA256:
            raise ValueError("Verifikasi model gagal. Silakan ulangi unduhan.")
        path.replace(directory / "model.safetensors")
    finally:
        path.unlink(missing_ok=True)


@st.cache_resource
def model_path():
    checkpoint = mapper.INDOBERT_DEFAULT
    required = ("cim_web.json", "config.json", "tokenizer.json", "model.safetensors")
    if all((checkpoint / name).is_file() for name in required):
        return checkpoint
    repository = setting("CIM_MODEL_REPO")
    if repository:
        from huggingface_hub import snapshot_download

        resolved = Path(snapshot_download(
            repo_id=repository, token=setting("HF_TOKEN") or None,
            allow_patterns=["*.json", "*.txt", "*.safetensors"],
        ))
        if all((resolved / name).is_file() for name in required):
            return resolved
    elif all((checkpoint / name).is_file() for name in required[:-1]):
        with st.spinner("Mengunduh model IndoBERT (498 MB)…"):
            download_checkpoint(checkpoint)
        return checkpoint
    raise ValueError("Checkpoint IndoBERT belum tersedia. Atur CIM_MODEL_REPO atau lengkapi models/indobert_web.")


@st.cache_data(show_spinner="Memuat katalog referensi…")
def reference_catalog():
    checkpoint = mapper.INDOBERT_DEFAULT
    if not (checkpoint / "corpus_topics.jsonl").is_file():
        raise FileNotFoundError("File corpus_topics.jsonl belum tersedia.")
    return mapper.reference_journals(checkpoint)


def read_saved(engine, table):
    with engine.connect() as connection:
        return [json.loads(row[0]) for row in connection.execute(select(table.c.metadata))]


def journal_record(fields, model):
    province = fields["province"]
    district = fields["district"]
    subdistrict = fields["subdistrict"]
    return {
        "id": "upload-" + uuid.uuid4().hex,
        "title": fields["title"], "topic": fields["topic"],
        "institution": fields["institution"], "year": fields["year"],
        "abstract": fields["abstract"], "keywords": fields.get("keywords", ""),
        "url": fields.get("url", ""), "provinces": [province] if province else [],
        "location": mapper.location_label(subdistrict or district or province),
        "locationSource": "inferred" if province else "", "topicModel": model,
        "source": "institution", "relevance": "relevant", "has_pdf": False,
        "editableLocation": {"province": province, "district": district, "subdistrict": subdistrict},
    }


def save_record(engine, table, record, digest):
    with engine.begin() as connection:
        connection.execute(table.insert().values(
            id=record["id"], digest=digest, metadata=json.dumps(record, ensure_ascii=False),
        ))


def location_fields(prefix, current=None, required=False):
    current = current or {}
    province_options = ([""] if not required else []) + sorted(PROVINCES, key=PROVINCES.get)
    province_default = current.get("province", "")
    province = st.selectbox(
        "Provinsi", province_options,
        index=province_options.index(province_default) if province_default in province_options else 0,
        format_func=lambda code: PROVINCES.get(code, "Belum diketahui"), key=prefix + "_province",
    )
    district_names = {item["code"]: item["name"] for item in DISTRICTS.get(province, [])}
    district_options = [""] + list(district_names)
    district_default = current.get("district", "")
    district = st.selectbox(
        "Kabupaten / kota", district_options,
        index=district_options.index(district_default) if district_default in district_options else 0,
        format_func=lambda code: district_names.get(code, "Belum diketahui"),
        key=prefix + "_district_" + province,
    )
    subdistrict_names = {item["code"]: item["name"] for item in SUBDISTRICTS.get(district, [])}
    subdistrict_options = [""] + list(subdistrict_names)
    subdistrict_default = current.get("subdistrict", "")
    subdistrict = st.selectbox(
        "Kecamatan", subdistrict_options,
        index=subdistrict_options.index(subdistrict_default) if subdistrict_default in subdistrict_options else 0,
        format_func=lambda code: subdistrict_names.get(code, "Belum diketahui"),
        key=prefix + "_subdistrict_" + district,
    )
    return province, district, subdistrict


def map_chart(counts):
    geojson = json.loads((ROOT / "provinces.geojson").read_text(encoding="utf-8"))
    codes = list(PROVINCES)
    values = [counts.get(code, 0) for code in codes]
    figure = go.Figure(go.Choropleth(
        geojson=geojson, featureidkey="properties.REGION_CODE", locations=codes,
        z=values, text=[PROVINCES[code] for code in codes], zmin=0,
        zmax=max(1, max(values, default=0)),
        colorscale=[[0, "#dfe8dc"], [.15, "#c7ddca"], [.4, "#91bda0"],
                    [.7, "#528c68"], [1, "#174c38"]],
        marker_line_color="#ffffff", marker_line_width=.6,
        showscale=False,
        hovertemplate="%{text}<br>%{z} dokumen<extra></extra>",
    ))
    figure.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
    figure.update_layout(height=310, margin=dict(l=0, r=0, t=0, b=0),
                         paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#103629"))
    return figure


def journal_details(record, engine, table, admin):
    topic = TOPICS.get(record["topic"], "Belum terklasifikasi")
    st.markdown(f"**{topic}**")
    st.caption(" · ".join(str(x) for x in [record["institution"], record["year"], record["location"]] if x)
               or "Metadata institusi, tahun, dan lokasi belum tersedia")
    if record.get("topicModel"):
        st.caption("Model topik · " + record["topicModel"])
    st.write(record["abstract"] or "Abstrak belum tersedia.")
    if record.get("keywords"):
        st.caption("Kata kunci · " + record["keywords"])
    if record.get("url") and mapper.valid_url(record["url"]):
        st.link_button("Buka sumber artikel ↗", record["url"])
    if record["source"] != "institution":
        return
    if not (admin or record["id"] in st.session_state.owned):
        return
    if st.checkbox("Koreksi lokasi", key="edit-" + record["id"]):
        province, district, subdistrict = location_fields(record["id"], record["editableLocation"])
        if st.button("Simpan lokasi", key="save-" + record["id"]):
            if province:
                mapper.validate_location(province, district, subdistrict)
            with engine.begin() as connection:
                updated = dict(record, provinces=[province] if province else [],
                               location=mapper.location_label(subdistrict or district or province),
                               locationSource="submitted" if province else "",
                               editableLocation=dict(province=province, district=district, subdistrict=subdistrict))
                connection.execute(table.update().where(table.c.id == record["id"]).values(
                    metadata=json.dumps(updated, ensure_ascii=False)))
            st.rerun()
    if st.checkbox("Konfirmasi penghapusan", key="confirm-" + record["id"]):
        if st.button("Hapus entri", key="delete-" + record["id"]):
            with engine.begin() as connection:
                connection.execute(table.delete().where(table.c.id == record["id"]))
            st.rerun()


@st.cache_data
def font_styles():
    rules = []
    for weight in (400, 600, 700):
        path = ROOT / "fonts" / f"poppins-{weight}.woff2"
        if path.exists():
            data = b64encode(path.read_bytes()).decode()
            rules.append(f"@font-face{{font-family:Poppins;font-weight:{weight};src:url(data:font/woff2;base64,{data})}}")
    return "".join(rules)


def style_page():
    st.html("<style>" + font_styles() + """
    .stApp, [data-testid="stAppViewContainer"] {background:#f5f5ee;color:#153c30}
    [data-testid="stHeader"] {background:transparent;height:0}
    [data-testid="stToolbar"] {display:none}
    .block-container {max-width:1380px;padding:2rem 5% 4rem}
    .stApp, .stApp p, .stApp input, [data-baseweb="select"], [role="dialog"] {
        font-family:Poppins,sans-serif;font-size:14px}
    .stApp .brand {font:700 32px/1.2 Poppins,sans-serif;letter-spacing:-1.7px;color:#174c38;padding:0}
    .stApp .brand, .stApp .section {margin:0!important;padding:0!important}
    .subline, .scale {font-size:13px;color:#53695e}
    .stApp button {border-radius:12px}
    .stApp button p {font-size:14px;font-weight:600}
    .stApp [data-baseweb="input"], .stApp [data-baseweb="select"]>div,
    .stApp [data-baseweb="base-input"], .stApp [data-testid="stPopover"] button {
        background:#fcfcf8;border-radius:12px;border-color:#d8dfd5}
    .summary {display:grid;grid-template-columns:repeat(4,1fr);border-radius:20px;
        padding:20px 0;background:#e2ebdf;margin:4px 0 8px}
    .summary div {padding:0 9%;color:#466451;font-size:13px}
    .summary div+div {border-left:1px solid #c7d6c6}
    .summary strong {display:block;font:600 31px/1.25 Poppins,sans-serif;letter-spacing:-1px;color:#124731}
    .stApp .section {font:600 19px/1.4 Poppins,sans-serif;letter-spacing:-.6px;padding:0;color:#143d2e}
    .scale {display:flex;align-items:center;gap:9px;justify-content:center;font-size:12px}
    .scale i {width:135px;height:7px;border-radius:8px;background:linear-gradient(90deg,#dfe8dc,#91bda0 40%,#528c68 70%,#174c38)}
    .ranking {display:grid;gap:18px;margin-top:6px}
    .ranking div {display:flex;justify-content:space-between;gap:8px;font-size:13px;align-items:baseline}
    .ranking b {font-weight:600}
    .ranking span {display:block;background:#dfe5db;border-radius:6px;margin-top:7px;height:6px}
    .ranking i {display:block;height:100%;background:#287052;border-radius:6px}
    .ranking article:first-child i {background:#103f2d}
    .st-key-catalog {border-top:1px solid #ccd7cc;padding-top:20px;margin-top:10px}
    .st-key-list [data-testid="stVerticalBlock"] {gap:0}
    [data-testid="stExpander"] details {border:0;border-bottom:1px solid #d9dfd5;border-radius:0;box-shadow:none}
    [data-testid="stExpander"] summary {padding:14px 4px}
    [data-testid="stExpander"] summary:hover {background:#e9eee4}
    [data-testid="stExpander"] details[open] {background:#fcfcf8;padding:0 12px;border-radius:14px}
    @media(min-width:641px) and (max-width:980px){
        .block-container {padding:1.3rem 3% 3rem}
        .summary div {padding:0 6%;font-size:12px}
        .ranking {gap:14px}
        .ranking div {font-size:12px}
        .stApp button p,.stApp input {font-size:13px}
    }
    @media(max-width:700px){
        .block-container {padding:1.3rem 5% 3rem}
        .summary {grid-template-columns:1fr 1fr;row-gap:18px}
        .summary div:nth-child(3) {border:0}
        .summary strong {font-size:25px}
        .summary div {font-size:12px}
    }
    </style>""")


@st.dialog("Tambah jurnal", width="large")
def add_journal(engine, table):
    st.caption("IndoBERT base p1 · 7 topik · PDF hingga 10 MB. Hanya metadata dan indeks yang disimpan.")
    uploaded = st.file_uploader("File PDF", type="pdf", key=f"pdf-{st.session_state.upload_version}")
    if st.button("Indeks PDF", type="primary", disabled=uploaded is None, use_container_width=True):
        raw = uploaded.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        try:
            if len(raw) > mapper.PDF_LIMIT or not raw.startswith(b"%PDF-"):
                raise ValueError("Pilih PDF yang valid dengan ukuran maksimal 10 MB.")
            with engine.connect() as connection:
                if connection.execute(select(table.c.id).where(table.c.digest == digest)).first():
                    raise ValueError("File ini sudah terindeks.")
            with st.spinner("Membaca PDF dan menentukan lokasi serta topik…"):
                fields, model_text = mapper.pdf_fields(raw, uploaded.name)
                result = mapper.suggest_topic({"title": fields["title"], "abstract": model_text}, model_path())
                fields["topic"] = result["topic"] or ""
                record = journal_record(fields, "IndoBERT" if fields["topic"] else "")
                save_record(engine, table, record, digest)
            st.session_state.owned.add(record["id"])
            st.session_state.upload_version += 1
            st.session_state.flash = f'{record["title"]} berhasil diindeks.'
            st.rerun()
        except IntegrityError:
            st.error("File ini sudah terindeks.")
        except (ValueError, OSError) as error:
            st.error(str(error))
    with st.expander("Tambah metadata manual"):
        title = st.text_input("Judul", max_chars=350)
        abstract = st.text_area("Abstrak", max_chars=8000)
        institution = st.text_input("Institusi", max_chars=180)
        publication_year = st.text_input("Tahun terbit (opsional)", max_chars=4)
        url = st.text_input("Tautan artikel (opsional)", max_chars=1000)
        chosen_topic = st.selectbox("Topik", [""] + list(TOPICS),
                                    format_func=lambda key: TOPICS.get(key, "Prediksi IndoBERT"))
        p, d, sub = location_fields("manual")
        if st.button("Simpan jurnal", disabled=not title.strip()):
            try:
                if publication_year and (not publication_year.isdigit() or len(publication_year) != 4
                                         or int(publication_year) < 1900):
                    raise ValueError("Tahun terbit harus terdiri dari empat digit.")
                if url and not mapper.valid_url(url):
                    raise ValueError("Tautan harus menggunakan HTTP atau HTTPS.")
                if not p:
                    code = mapper.infer_location(title, abstract)
                    p = code[:2]
                    d = mapper.code_prefix(code, 2) if "." in code else ""
                    sub = code if code.count(".") == 2 else ""
                model = ""
                if not chosen_topic:
                    with st.spinner("Menentukan topik…"):
                        decision = mapper.suggest_topic({"title": title, "abstract": abstract}, model_path())
                    chosen_topic = decision["topic"] or ""
                    model = "IndoBERT" if chosen_topic else ""
                fields = dict(title=title.strip(), abstract=abstract.strip(), institution=institution.strip(),
                              year=int(publication_year) if publication_year else None, url=url.strip(),
                              topic=chosen_topic, province=p, district=d, subdistrict=sub)
                record = journal_record(fields, model)
                identity = json.dumps([mapper.normalize(title), mapper.normalize(institution),
                                       fields["year"], p, d, sub])
                digest = hashlib.sha256(("manual:" + identity).encode()).hexdigest()
                save_record(engine, table, record, digest)
                st.session_state.owned.add(record["id"])
                st.session_state.flash = f'{record["title"]} berhasil ditambahkan.'
                st.rerun()
            except IntegrityError:
                st.error("Jurnal ini sudah terdaftar.")
            except (ValueError, OSError) as error:
                st.error(str(error))


def number(value):
    return f"{value:,}".replace(",", ".")


def reset_filters():
    for key in ("search", "province", "topic", "year", "source", "institution"):
        st.session_state["filter_" + key] = ""


def main():
    style_page()
    database_url = setting("DATABASE_URL", "sqlite:///" + (ROOT / "streamlit_metadata.sqlite3").as_posix())
    engine, table = storage(database_url)
    reference = reference_catalog()
    st.session_state.setdefault("owned", set())
    st.session_state.setdefault("upload_version", 0)
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    secret = setting("CIM_ADMIN_PASSWORD")
    admin = False
    header = st.columns([3, 1.6, 1.3] if secret else [3, 1.1], vertical_alignment="center")
    header[0].html('<h1 class="brand">JejakBakti</h1><div class="subline">Peta pengabdian masyarakat Indonesia</div>')
    if header[1].button("Tambah jurnal", icon=":material/add:", type="primary", use_container_width=True):
        add_journal(engine, table)
    if secret:
        with header[2].popover("Pengelola"):
            password = st.text_input("Akses pengelola", type="password")
            admin = bool(password) and hmac.compare_digest(password, secret)

    saved = read_saved(engine, table)
    journals = list(reversed(saved)) + reference
    filters = st.columns([1.8, 1.65, 1.45, 1])
    search = filters[0].text_input("Cari jurnal", placeholder="Cari jurnal atau lokasi…",
                                   label_visibility="collapsed", key="filter_search")
    province = filters[1].selectbox("Provinsi", [""] + sorted(PROVINCES, key=PROVINCES.get),
                                    format_func=lambda x: PROVINCES.get(x, "Semua provinsi"),
                                    label_visibility="collapsed", key="filter_province")
    topic = filters[2].selectbox("Topik", [""] + list(TOPICS), key="filter_topic",
                                  format_func=lambda x: TOPICS.get(x, "Semua topik"), label_visibility="collapsed")
    active = sum(bool(st.session_state.get("filter_" + k)) for k in ("year", "source", "institution"))
    with filters[3].popover(f"Filter ({active})" if active else "Filter", icon=":material/tune:", use_container_width=True):
        years = sorted({j["year"] for j in journals if j["year"]}, reverse=True)
        year = st.selectbox("Tahun", [""] + years, format_func=lambda x: str(x or "Semua tahun"), key="filter_year")
        sources = {"": "Semua sumber", "institution": "Jurnal ditambahkan", "dataset": "Anotasi awal",
                   "prediction": "Tinjauan otomatis", "corpus": "Korpus"}
        source = st.selectbox("Sumber data", list(sources), format_func=sources.get, key="filter_source")
        institution = st.selectbox("Institusi", [""] + sorted({j["institution"] for j in journals if j["institution"]}),
                                   format_func=lambda x: x or "Semua institusi", key="filter_institution")
        st.button("Atur ulang semua filter", on_click=reset_filters)
    query = {key: [str(value)] for key, value in dict(q=search, province=province, topic=topic,
             year=year, source=source, institution=institution, facets="0").items()}
    signature = tuple((k, v[0]) for k, v in query.items())
    if st.session_state.get("last_filter") != signature:
        st.session_state.catalog_page = 1
        st.session_state.last_filter = signature
    page = st.session_state.get("catalog_page", 1)
    query["page"] = [str(page)]
    result = mapper.dashboard(journals, query)
    counts = {province: result["total"]} if province else result["provinces"]
    metrics = [("Total jurnal", result["total"]), ("Terpetakan", result["mapped"]),
               ("Tanpa lokasi", result["unmapped"]), ("Provinsi tercakup", sum(v > 0 for v in counts.values()))]
    st.html('<div class="summary">' + "".join(
        f"<div>{label}<strong>{number(value)}</strong></div>" for label, value in metrics) + "</div>")
    left, right = st.columns([2.1, 1], gap="medium")
    left.html('<h2 class="section">Sebaran pengabdian</h2>')
    left.plotly_chart(map_chart(counts), use_container_width=True, theme=None, config={"displayModeBar": False})
    left.html(f'<div class="scale">0 <i></i> {number(max(counts.values(), default=0))} jurnal</div>')
    right.html('<h2 class="section">Topik terbanyak</h2>')
    rows = result["topics"].most_common(7)
    if rows:
        right.html('<div class="ranking">' + "".join(
            f'<article><div>{escape(TOPICS.get(key, key))}<b>{number(value)}</b></div>'
            f'<span><i style="width:{value / rows[0][1]:.2%}"></i></span></article>'
            for key, value in rows) + '</div>')
    else:
        right.caption("Belum ada topik pada filter ini.")

    with st.container(key="catalog"):
        title, pager = st.columns([5, 1], vertical_alignment="center")
        title.html('<h2 class="section">Daftar jurnal</h2>')
        if not result["total"]:
            st.info("Tidak ada jurnal sesuai filter.")
            return
        page = min(page, result["pages"])
        st.session_state.catalog_page = page
        pager.number_input("Halaman", min_value=1, max_value=result["pages"], step=1,
                           key="catalog_page", label_visibility="collapsed")
        title.caption(f'{number(result["total"])} jurnal · Halaman {page} dari {result["pages"]}')
        with st.container(key="list"):
            for record in result["journals"]:
                with st.expander(record["title"]):
                    journal_details(record, engine, table, admin)


if __name__ == "__main__":
    main()
