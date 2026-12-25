import io
import pickle
from pathlib import Path
import numpy as np
import streamlit as st
from deepface import DeepFace
from google.oauth2 import service_account
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

st.set_page_config(
    page_title="FaceFind — Patil Photography & Graphics",
    page_icon="📸",
    layout="centered",
)

# Dark-mode FaceFind UI matching your HTML design
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    #MainMenu, footer, header {visibility: hidden;}
    .stApp {
        background:
            radial-gradient(ellipse at 75% -10%, #25204a 0, transparent 35%),
            radial-gradient(ellipse at 0 45%, #102b38 0, transparent 28%),
            #090b12;
        color: #f5f7ff;
        font-family: 'DM Sans', sans-serif;
    }
    .block-container {
        max-width: 960px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .top-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 2.2rem;
        flex-wrap: wrap;
        gap: 12px;
    }
    .brand-name {
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 700;
        font-size: 1.35rem;
        letter-spacing: -0.6px;
        color: #f5f7ff;
    }
    .brand-name span { color: #a99aff; }
    .privacy-pill {
        border: 1px solid #283448;
        background: #111827aa;
        color: #aebbd0;
        border-radius: 99px;
        padding: 7px 14px;
        font-size: 0.78rem;
        display: inline-flex;
        align-items: center;
        gap: 8px;
    }
    .privacy-dot {
        width: 7px;
        height: 7px;
        background: #5de0ae;
        border-radius: 50%;
        box-shadow: 0 0 10px #5de0ae;
        display: inline-block;
    }
    .hero {
        text-align: center;
        margin: 0 auto 2rem auto;
        max-width: 700px;
    }
    .eyebrow {
        color: #a99aff;
        text-transform: uppercase;
        letter-spacing: 2.4px;
        font-size: 0.7rem;
        font-weight: 700;
    }
    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(2.1rem, 5vw, 3.6rem);
        line-height: 1.05;
        letter-spacing: -2px;
        margin: 12px 0;
        color: #f5f7ff;
    }
    .hero h1 em {
        font-style: normal;
        background: linear-gradient(90deg, #a88aff, #5cdaeb);
        -webkit-background-clip: text;
        background-clip: text;
        color: transparent;
    }
    .hero p {
        color: #929bb0;
        font-size: 0.96rem;
        line-height: 1.65;
    }
    .panel-card {
        background: linear-gradient(145deg, #151b29ed, #101521ed);
        border: 1px solid #252d40;
        border-radius: 20px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1.2rem;
    }
    .step-label {
        font-size: 0.68rem;
        color: #a99aff;
        letter-spacing: 1.4px;
        font-weight: 700;
        text-transform: uppercase;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        justify-content: center;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        background: #111521;
        border: 1px solid #252d40;
        border-radius: 12px;
        padding: 0.5rem 1.2rem;
        color: #aebbd0;
        font-family: 'DM Sans', sans-serif;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(100deg, #a98bff, #65dce8) !important;
        color: #0a1020 !important;
        border-color: transparent !important;
    }
    .dl-btn {
        display: block;
        text-align: center;
        border-radius: 12px;
        padding: 0.55rem 0.9rem;
        margin: 0.45rem 0 1.2rem 0;
        font-weight: 700;
        font-size: 0.85rem;
        text-decoration: none;
        color: #0a1020 !important;
        background: linear-gradient(100deg, #a98bff, #65dce8);
    }
    .dl-btn:hover { filter: brightness(1.08); }
    [data-testid="stImage"] img {
        border-radius: 15px;
        border: 1px solid #252d40;
    }
    .site-footer {
        text-align: center;
        color: #68748a;
        font-size: 0.78rem;
        margin-top: 2.5rem;
        line-height: 1.7;
    }
    .site-footer a { color: #56d8e8; text-decoration: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Top Header Bar
st.markdown(
    """
    <div class="top-bar">
        <div class="brand-name">Face<span>Find</span> · Patil Photography</div>
        <div class="privacy-pill"><span class="privacy-dot"></span> Private event photo search</div>
    </div>
    <div class="hero">
        <div class="eyebrow">AI-powered photo discovery</div>
        <h1>Find every moment.<br><em>By a face.</em></h1>
        <p>Take a clear selfie or upload a reference photo, and FaceFind will instantly pull up your matching pictures from our event gallery.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Optional: display logo.png if uploaded to GitHub
logo_path = Path(__file__).parent / "logo.png"
if logo_path.exists():
    c1, c2, c3 = st.columns([1.2, 1, 1.2])
    with c2:
        st.image(str(logo_path), use_container_width=True)

INDEX_PATH = Path(__file__).parent / "index.pkl"
SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp"}

def get_drive_service():
    creds = service_account.Credentials.from_service_account_info(
        st.secrets["gcp_service_account"],
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
    )
    return build("drive", "v3", credentials=creds)

@st.cache_resource(ttl=600)  # Automatically re-checks Drive for new photos every 10 minutes
def load_and_sync_index():
    # 1. Load existing index if present
    if INDEX_PATH.exists():
        with open(INDEX_PATH, "rb") as f:
            index = pickle.load(f)
    else:
        index = []

    # 2. Skip Drive sync cleanly if secrets aren't configured yet
    if "gcp_service_account" not in st.secrets or "EVENT_FOLDER_ID" not in st.secrets:
        return index

    indexed_ids = {item["file_id"] for item in index}

    # 3. List all images currently in your Google Drive EventPhotos folder
    service = get_drive_service()
    folder_id = st.secrets["EVENT_FOLDER_ID"]
    res = service.files().list(
        q=f"'{folder_id}' in parents and trashed=false",
        fields="files(id, name)",
        pageSize=1000,
    ).execute()
    drive_files = res.get("files", [])

    # 4. Find only NEW photos not yet in index.pkl
    new_files = [
        f for f in drive_files
        if f["id"] not in indexed_ids and Path(f["name"]).suffix.lower() in SUPPORTED_EXT
    ]

    # 5. Download and index only the new photos
    if new_files:
        temp_img = Path(__file__).parent / "temp_sync.jpg"
        for f in new_files:
            request = service.files().get_media(fileId=f["id"])
            buf = io.BytesIO()
            downloader = MediaIoBaseDownload(buf, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
            temp_img.write_bytes(buf.getvalue())

            try:
                reps = DeepFace.represent(
                    img_path=str(temp_img),
                    model_name="ArcFace",
                    detector_backend="retinaface",
                    enforce_detection=True,
                    align=True,
                )
                for r in reps:
                    index.append({
                        "file_id": f["id"],
                        "filename": f["name"],
                        "url": f"https://drive.google.com/uc?export=view&id={f['id']}",
                        "embedding": r["embedding"],
                    })
            except ValueError:
                pass  # No clear face in photo; skip cleanly

        with open(INDEX_PATH, "wb") as f:
            pickle.dump(index, f)

    return index

def cosine_distance(a, b):
    a, b = np.array(a), np.array(b)
    return 1.0 - float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

index = load_and_sync_index()

st.markdown(
    """
    <div class="panel-card">
        <div class="step-label">Step 01 · Reference</div>
        <h3 style="margin:4px 0 0 0; font-family:'Space Grotesk',sans-serif; color:#f5f7ff;">Choose or capture your face</h3>
    </div>
    """,
    unsafe_allow_html=True,
)

# Upload / native phone HD camera is first for sharper selfies
tab_upload, tab_cam = st.tabs(["Take / Upload HD Selfie", "Quick Browser Camera"])
img_file = None

with tab_upload:
    up_file = st.file_uploader(
        "Tap to take a clear HD selfie with your phone camera or choose a photo (JPG, PNG, WEBP)",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if up_file:
        img_file = up_file

with tab_cam:
    cam_file = st.camera_input("Look straight at the camera in good lighting")
    if cam_file:
        img_file = cam_file

# Sensitivity slider for tuning (lower = stricter, higher = more matches)
THRESHOLD = st.slider(
    "Match strictness (lower = stricter, higher = more matches)",
    min_value=0.35,
    max_value=0.75,
    value=0.55,
    step=0.01,
)

if img_file is not None:
    with st.spinner("Scanning the event gallery for matching faces..."):
        temp_path = Path(__file__).parent / "temp_selfie.jpg"
        with open(temp_path, "wb") as f:
            f.write(img_file.getbuffer())

        try:
            reps = DeepFace.represent(
                img_path=str(temp_path),
                model_name="ArcFace",
                detector_backend="retinaface",
                enforce_detection=True,
                align=True,
            )
        except ValueError:
            reps = []

        if not reps:
            st.warning("No clear face detected. Please try a well-lit, front-facing photo with no blur or sunglasses.")
        else:
            # Always pick the largest (closest) face in the selfie
            reps = sorted(
                reps,
                key=lambda r: r["facial_area"]["w"] * r["facial_area"]["h"],
                reverse=True,
            )
            selfie_emb = reps[0]["embedding"]

            matches = {}
            for item in index:
                dist = cosine_distance(selfie_emb, item["embedding"])
                if dist <= THRESHOLD:
                    fid = item["file_id"]
                    if fid not in matches or dist < matches[fid]["dist"]:
                        matches[fid] = {"file_id": fid, "dist": dist}

            sorted_matches = sorted(matches.values(), key=lambda x: x["dist"])

            if not sorted_matches:
                st.info("No close matches found. Try moving the slider slightly higher or using another selfie with better lighting.")
            else:
                st.success(f"Found {len(sorted_matches)} matching photo(s)!")
                cols = st.columns(2)
                for i, m in enumerate(sorted_matches):
                    fid = m["file_id"]
                    thumb_url = f"https://drive.google.com/thumbnail?id={fid}&sz=w1000"
                    view_url = f"https://drive.google.com/file/d/{fid}/view"
                    with cols[i % 2]:
                        st.image(thumb_url, use_container_width=True)
                        st.markdown(
                            f'<a class="dl-btn" href="{view_url}" target="_blank">↓ Open / Download Photo {i+1}</a>',
                            unsafe_allow_html=True,
                        )

# Instant manual sync button for newly uploaded Drive photos
if st.button("Refresh Photo Index"):
    st.cache_resource.clear()
    st.rerun()

st.markdown(
    """
    <div class="site-footer">
        FaceFind · Smart photo search by <strong>Patil Photography &amp; Graphics</strong><br>
        Instagram: <a href="https://instagram.com/patil.photographyandstories" target="_blank">@patil.photographyandstories</a>
    </div>
    """,
    unsafe_allow_html=True,
)