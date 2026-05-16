import streamlit as st
from groq import Groq
import os

st.set_page_config(page_title="AI Meeting Agent")
st.title("ScribeAI: Audio to Action Items")
st.write("Upload an audio recording of a meeting, and the AI will extract actionable tasks.")

# Secure API Key Input
api_key = st.text_input("Enter your Groq API Key:", type="password")

# File uploader for audio files (m4a, mp3, wav)
uploaded_file = st.file_uploader("Choose an audio file", type=["m4a", "mp3", "wav"])

if st.button("Generate Task List") and uploaded_file and api_key:
    with st.spinner("Processing audio and generating tasks..."):
        try:
            client = Groq(api_key=api_key)
            
            # Save the uploaded file temporarily to disk
            with open("temp_audio.mp3", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Step 1: Transcribe the audio using Groq's Whisper model
            with open("temp_audio.mp3", "rb") as audio_file:
                transcription = client.audio.transcriptions.create(
                    file=("temp_audio.mp3", audio_file.read()),
                    model="whisper-large-v3",
                    response_format="text"
                )
            
            # Step 2: Feed the text transcript into Llama 3 to extract tasks
            system_prompt = """You are an agile software development tech lead. Review this voice note transcript from a standup meeting. Categorize the notes into: 1. Features to build, 2. Bugs to fix, 3. Who is assigned to what.
            (if mentioned). Format the output as a beautiful Markdown Checklist."""
            
            completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": transcription}
                ],
                model="llama-3.3-70b-versatile",
            )
            
            # Clean up the temporary file
            os.remove("temp_audio.mp3")
            
            # Display Results
            st.success("Analysis Complete!")
            st.subheader("Transcript Preview:")
            st.caption(transcription)
            
            st.markdown("---")
            st.subheader("📋 Extracted Action Items:")
            st.write(completion.choices[0].message.content)
            
        except Exception as e:
            st.error(f"Error: {e}")