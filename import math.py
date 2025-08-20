import math
from youtube_transcript_api import YouTubeTranscriptApi
from transformers import pipeline

def get_video_transcript(video_id):
    """
    Retrieve the transcript for a YouTube video using its video ID.
    """
    try:
        transcript = YouTubeTranscriptApi.get_transcript(video_id)
        # Combine transcript into a single string
        text = " ".join([item['text'] for item in transcript])
        return text
    except Exception as e:
        print(f"Error retrieving transcript: {e}")
        return None

def split_text_into_chunks(text, max_chunk_size=1000):
    """
    Split the text into smaller chunks to fit the model's input size.
    """
    words = text.split()
    num_chunks = math.ceil(len(words) / max_chunk_size)
    return [" ".join(words[i * max_chunk_size:(i + 1) * max_chunk_size]) for i in range(num_chunks)]

def summarize_text_chunks(chunks, model_name="t5-small", max_length=100):
    """
    Summarize each chunk of text using a Transformer model.
    """
    summarizer = pipeline("summarization", model=model_name)
    summaries = []
    for i, chunk in enumerate(chunks):
        print(f"Summarizing chunk {i + 1} of {len(chunks)}...")
        try:
            summary = summarizer(chunk, max_length=max_length, min_length=30, do_sample=False)
            summaries.append(summary[0]['summary_text'])
        except Exception as e:
            print(f"Error summarizing chunk {i + 1}: {e}")
    return summaries

def main():
    # Replace this with the YouTube video ID you want to summarize
    video_id = "YOUR_VIDEO_ID"
    
    print("Fetching transcript...")
    transcript = get_video_transcript(video_id)
    if not transcript:
        print("Failed to retrieve transcript.")
        return

    print("Transcript retrieved successfully!")
    
    # Split the transcript into manageable chunks
    print("Splitting transcript into chunks...")
    chunks = split_text_into_chunks(transcript)
    print(f"Transcript split into {len(chunks)} chunks.")

    # Summarize each chunk
    print("Summarizing transcript...")
    summaries = summarize_text_chunks(chunks)

    # Combine the summaries into a final summary
    final_summary = " ".join(summaries)
    print("\n--- Final Video Summary ---")
    print(final_summary)

if __name__ == "__main__":
    main()
