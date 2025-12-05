from youtube_transcript_api import YouTubeTranscriptApi

# DIAGNOSTIC: Print where the library is coming from (just to be sure)
import youtube_transcript_api
print(f"🔍 Using youtube_transcript_api from: {youtube_transcript_api.__file__}")

# List of Video IDs to process
# Example IDs provided:
video_ids = ['FWQf9BpVZWg', 'Tg6CCPJ09K8', 'ZY0V2zl9IoU', 'u3t5MSxZpqE'] 
file_name = 'transcripts.txt'

# 1. Instantiate the API (As per your professor's instructions)
try:
    ytt_api = YouTubeTranscriptApi()
    print("✅ API Instantiated successfully.")
except Exception as e:
    print(f"❌ Error instantiating API: {e}")
    exit()

print(f"🚀 Starting transcription for {len(video_ids)} videos...")

with open(file_name, 'a', encoding='utf-8') as file:
    
    for video_id in video_ids:
        try:
            # 2. Use .fetch(video_id) instead of static methods
            transcript = ytt_api.fetch(video_id)
            
            full_text = ''
            
            # 3. Iterate over .snippets. Check if 'transcript' has 'snippets' attribute, otherwise try iterating directly
            if hasattr(transcript, 'snippets'):
                iterable_snippets = transcript.snippets
            else:
                iterable_snippets = transcript

            for snippet in iterable_snippets:
                # 4. Use .text property instead of ['text'] dict key
                # We use getattr just to be safe, defaulting to .text
                text_content = getattr(snippet, 'text', str(snippet))
                full_text += text_content + ' ' 
                
            # HEADER MUST MATCH indexer.py REGEX (English)
            file.write(f"--- VIDEO ID: {video_id} ---\n")
            file.write(full_text.strip())
            file.write("\n\n") 
            
            print(f"✅ Success: Transcript for ID {video_id} added.")

        except Exception as e:
            # Error handling
            error_message = f"--- ERROR: Failed to fetch ID {video_id} --- Detail: {e}\n"
            file.write(error_message)
            file.write("\n")
            print(f"❌ Error: {error_message.strip()}")

print(f"\nDone! All transcripts were saved/appended to {file_name}")