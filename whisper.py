# whisper.py

import openai
from openai import AzureOpenAI
from constants import AZURE_ENDPOINT, API_KEY, WHISPER_API_VERSION, WHISPER_MODEL

# Function to transcribe customer audio complaints using the Whisper model


def transcribe_audio(audio_file_path, output_dir="output"):
    """
    Transcribes an audio file into text using OpenAI's Whisper model.

    Args:
    audio_file_path (str): The path to the audio file to be transcribed.

    Returns:
    str: The transcribed text of the audio file.
    """
    client = AzureOpenAI(
        api_version=WHISPER_API_VERSION,
        azure_endpoint=AZURE_ENDPOINT,
        api_key=API_KEY,
    )

    # Open the audio file in binary mode
    response = client.audio.transcriptions.create(
        file=open(audio_file_path, "rb"),
        model=WHISPER_MODEL,  # Specify the Whisper model to be used.
    )

    with open(f"{output_dir}/transcription.txt", "w") as text_file:
        text_file.write(response.text)

    # Extract and return the transcription
    return response.text

# Example Usage (for testing purposes, remove/comment when deploying):
# if __name__ == "__main__":
#     transcription = transcribe_audio("audio/delivery_delay.mp3")
#     print(transcription)
