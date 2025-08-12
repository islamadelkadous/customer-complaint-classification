# main.py

# Import functions from other modules
from whisper import transcribe_audio
from dalle import generate_image
from vision import describe_image
from gpt import classify_with_gpt
from openai import AzureOpenAI
from constants import AZURE_ENDPOINT, API_KEY, DALL_E_API_VERSION, DALL_E_MODEL

# Main function to orchestrate the workflow


def main():
    """
    Orchestrates the workflow for handling customer complaints.
    
    Steps include:
    1. Transcribe the audio complaint.
    2. Create a prompt from the transcription.
    3. Generate an image representing the issue.
    4. Describe the generated image.
    5. Annotate the reported issue in the image.
    6. Classify the complaint into a category/subcategory pair.
    
    Returns:
    None
    """

    try:
        # Step 1: Transcribe the audio complaint
        audio_file_path = "audio/speech.mp3"  # Replace with actual path
        transcription = transcribe_audio(audio_file_path)
        if not transcription:
            print("Failed to transcribe audio.")
            return

        # Step 2: Create a prompt from the transcription
        prompt = f"Customer complaint: {transcription}"

        # Step 3: Generate an image based on the prompt
        image_path = generate_image(prompt)
        if not image_path:
            print("Failed to generate image.")
            return

        # # Step 4: Describe the generated image
        image_description = describe_image(image_path)
        if not image_description:
            print("Failed to describe image.")
            return

        # Step 5: Classify the complaint based on the image description
        classification = classify_with_gpt(image_description, transcription)
        if not classification:
            print("Failed to classify the complaint.")
            return

        # Step 6: Print or store the results as required
        print("Transcription:", transcription)
        print("Image Description:", image_description)
        print("Classification:", classification)

    except Exception as e:
        print(f"An error occurred in the workflow: {e}")

# Example Usage (for testing purposes, remove/comment when deploying):
if __name__ == "__main__":
    main()
