# Final code for audio detection

import moviepy.editor as mp 
import speech_recognition as sr
from transformers import pipeline, BartTokenizer
import pysrt
import os
from pydub import AudioSegment
from pydub.silence import split_on_silence

# Initialize summarizer and tokenizer
summarizer = pipeline("summarization")
tokenizer = BartTokenizer.from_pretrained("facebook/bart-large-cnn")

# Function to extract subtitles from a video (if available)
def extract_subtitles(video_file):
    subtitles = None
    try:
        subtitle_file = video_file.replace('.mp4', '.srt')
        if os.path.exists(subtitle_file):
            subtitles = pysrt.open(subtitle_file)
        else:
            print("No subtitle file found.")
    except Exception as e:
        print(f"Error extracting subtitles: {e}")
    return subtitles

# Function to split audio into smaller chunks
def split_audio(audio_file):
    sound = AudioSegment.from_wav(audio_file)
    chunks = split_on_silence(sound, min_silence_len=500, silence_thresh=-40)
    return chunks

# Function to extract audio and convert speech to text
def audio_to_text(video_file):
    recognizer = sr.Recognizer()
    audio_file = "temp_audio.wav"

    # Extract audio from the video
    video_clip = mp.VideoFileClip(video_file)
    video_clip.audio.write_audiofile(audio_file, codec='pcm_s16le')

    # Split audio into smaller chunks
    print("Splitting audio into smaller chunks...")
    chunks = split_audio(audio_file)
    os.remove(audio_file)  # Remove original large file

    # Recognize each chunk
    full_text = ""
    for i, chunk in enumerate(chunks):
        chunk_file = f"chunk_{i}.wav"
        try:
            chunk.export(chunk_file, format="wav")
            with sr.AudioFile(chunk_file) as source:
                audio = recognizer.record(source)
                print(f"Recognizing chunk {i + 1}/{len(chunks)}...")
                text = recognizer.recognize_google(audio)
                full_text += text + " "
        except sr.UnknownValueError:
            print(f"Chunk {i + 1} could not be understood.")
            full_text += "[UNRECOGNIZED AUDIO] "
        except sr.RequestError as e:
            print(f"Google Speech Recognition request failed: {e}")
        finally:
            # Ensure the file is closed and deleted
            if os.path.exists(chunk_file):
                os.remove(chunk_file)

    return full_text.strip()
# Function to split text into smaller chunks for summarization
def split_text_into_chunks(text, max_tokens=1024):
    """
    Splits text into chunks based on the model's maximum token limit.
    """
    tokenized_text = tokenizer.encode(text, truncation=False)
    num_tokens = len(tokenized_text)

    chunks = []
    for i in range(0, num_tokens, max_tokens):
        chunk_tokens = tokenized_text[i:i + max_tokens]
        chunks.append(tokenizer.decode(chunk_tokens, skip_special_tokens=True))
    return chunks

# Function to summarize text using transformers
def summarize_text(text):
    """
    Summarizes the input text using the Transformer model.
    """
    if not text.strip():
        return "No content to summarize."

    # Clean up [UNRECOGNIZED AUDIO] from text
    cleaned_text = text.replace("[UNRECOGNIZED AUDIO]", "").strip()
    if not cleaned_text:
        return "No meaningful content to summarize."

    print("Generating summary using transformer model...")
    chunks = split_text_into_chunks(cleaned_text)
    summaries = []

    for i, chunk in enumerate(chunks):
        try:
            print(f"Summarizing chunk {i + 1}/{len(chunks)}...")
            summary = summarizer(chunk, max_length=200, min_length=50, do_sample=False)
            summaries.append(summary[0]['summary_text'])
        except Exception as e:
            print(f"Error summarizing chunk {i + 1}: {e}")
            summaries.append("[ERROR PROCESSING CHUNK]")

    # Combine the summaries
    return " ".join(summaries)

# Main function for video summarization
def video_summary(video_file):
    """
    Processes the video file, extracts subtitles or speech-to-text,
    and generates a summarized version.
    """
    print(f"Processing video: {video_file}")
    
    # Step 1: Try extracting subtitles
    subtitles = extract_subtitles(video_file)
    subtitle_text = ""
    if subtitles:
        for sub in subtitles:
            subtitle_text += sub.text + " "
    
    # Step 2: If no subtitles, extract speech from audio
    if not subtitle_text:
        print("No subtitles found, extracting speech from audio...")
        subtitle_text = audio_to_text(video_file)

    # Step 3: Summarize the text extracted
    if subtitle_text:
        return summarize_text(subtitle_text)
    else:
        return "No content extracted from the video."


# Get input from the user
video_file = input("Enter the full path to your video file (e.g., C:/path/to/video.mp4): ")

# Check if the file exists
if not os.path.exists(video_file):
    print("The file path you entered does not exist. Please try again.")
else:
    summary = video_summary(video_file)
    print("\nSummary of the Video:")
    print(summary)