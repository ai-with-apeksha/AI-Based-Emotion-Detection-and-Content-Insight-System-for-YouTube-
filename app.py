import streamlit as st
import torch
from collections import Counter
from googleapiclient.discovery import build
import os

from backend import (
    load_roberta,
    load_gnn,
    load_capsnet,
    analyze_comments,
    generate_recommendations
)

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="🎥 YouTube Emotion Analyzer",
    layout="centered"
)

st.title("🎥 YouTube Emotion Analyzer")
st.caption("RoBERTa + GNN + CapsuleNet + AI Content Suggestions")

# ---------------- INPUT ----------------
youtube_url = st.text_input("Enter YouTube Video URL")
analyze_btn = st.button("Analyze")

SAMPLE_N = 5  # number of comments to show


# ---------------- HELPERS ----------------
def extract_video_id(url):
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    return None


def fetch_comments(video_id):
    youtube = build(
        "youtube",
        "v3",
        developerKey=st.secrets["YOUTUBE_API_KEY"]
    )

    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100,
        textFormat="plainText"
    )

    response = request.execute()

    comments = [
        item["snippet"]["topLevelComment"]["snippet"]["textDisplay"]
        for item in response.get("items", [])
    ]

    return comments


# ---------------- MAIN LOGIC ----------------
if analyze_btn:

    if youtube_url.strip() == "":
        st.error("Please enter a YouTube URL.")
        st.stop()

    video_id = extract_video_id(youtube_url)
    if not video_id:
        st.error("Invalid YouTube URL.")
        st.stop()

    # -------- Fetch Comments --------
    with st.spinner("Fetching YouTube comments..."):
        comments = fetch_comments(video_id)

    if len(comments) == 0:
        st.error("No comments found for this video.")
        st.stop()

    st.success(f"Fetched {len(comments)} comments")

    # -------- Load Models --------
    with st.spinner("Loading models..."):
        tokenizer, roberta = load_roberta("models/roberta_6cls")
        gnn = load_gnn("models/gnn_6cls.pt")
        capsnet = load_capsnet("models/capsnet_6cls.pt")

    st.success("Models loaded successfully")

    # -------- Emotion Analysis --------
    with st.spinner("Analyzing emotions..."):
        final_emotions, intensity_scores = analyze_comments(
            comments,
            tokenizer,
            roberta,
            gnn,
            capsnet
        )

    st.success("Emotion analysis completed")

    # -------- Stats --------
    emotion_counts = dict(Counter(final_emotions))
    avg_intensity = float(intensity_scores.mean())

    # -------- Visualizations --------
    st.subheader("📊 Emotion Distribution")
    st.bar_chart(emotion_counts)

    st.subheader("🔥 Emotion Intensity (Relative Confidence)")
    st.line_chart(intensity_scores.tolist())
    st.write(f"**Average Intensity:** `{avg_intensity:.3f}`")

    # -------- Sample Predictions --------
    st.subheader("📝 Sample Predictions")

    for i, (comment, emotion, intensity) in enumerate(
        zip(
            comments[:SAMPLE_N],
            final_emotions[:SAMPLE_N],
            intensity_scores[:SAMPLE_N]
        )
    ):
        st.markdown(f"**Comment {i+1}:** {comment}")
        st.markdown(f"- 🎭 Emotion: **{emotion}**")
        st.markdown(f"- 🔥 Intensity: `{float(intensity):.3f}`")
        st.markdown("---")

    # -------- OpenAI Recommendations --------
    st.subheader("🧠 AI-Powered Content & Scheduling Suggestions")

    if not os.environ.get("OPENAI_API_KEY"):
        st.warning("OpenAI API key not found. Add it to .streamlit/secrets.toml")
    else:
        with st.spinner("Generating AI recommendations..."):
            recommendations = generate_recommendations(
                emotion_counts,
                avg_intensity
            )
        st.markdown(recommendations)
