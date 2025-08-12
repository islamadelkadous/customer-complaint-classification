# gpt.py

import json
from openai import AzureOpenAI
from constants import AZURE_ENDPOINT, API_KEY, GPT_API_VERSION, GPT_MODEL

# Function to classify the customer complaint based on the image description


def classify_with_gpt(image_description, transcribed_text, categories_file="categories.json", output_dir="output"):
    """
    Classifies the customer complaint into a category/subcategory based on the image description and transcribed text.

    Args:
    image_description (str): The description of the image.
    transcribed_text (str): The transcribed text from the audio complaint.
    categories_file (str): Path to the JSON file containing categories and subcategories.

    Returns:
    str: The category and subcategory of the complaint.
    """

    client = AzureOpenAI(
            api_version=GPT_API_VERSION,
            azure_endpoint=AZURE_ENDPOINT,
            api_key=API_KEY,
        )
    # TODO: Create a prompt that includes the image description and other relevant details.

    with open(categories_file, "r") as file:
            categories = json.load(file)

    prompt = (
            "Based on the following image description and transcribed text, classify the customer complaint into a category and subcategory.\n\n"
            f"Image Description: {image_description}\n"
            f"Transcribed Text: {transcribed_text}\n\n"
            "Categories and Subcategories:\n"
            f"{json.dumps(categories, indent=2)}\n\n"
            "Provide the category and subcategory in the format: 'Category: <category>, Subcategory: <subcategory>'."
        )

    # TODO: Call the GPT model to classify the complaint based on the prompt.

    response = client.chat.completions.create(
        messages=[
            {
                "role": "system",
                "content": "You are a helpful assistant.",
            },
            {
                "role": "user",
                "content": prompt,
            }
        ],
        max_tokens=4096,
        temperature=1.0,
        top_p=1.0,
        model=GPT_MODEL
    )

    # TODO: Extract and return the classification result.

    print("Response from GPT:", response)

    classification = response.choices[0].message.content.strip()

    # Store the classification in a text file
    with open(f"{output_dir}/classification.txt", "w") as text_file:
        text_file.write(classification)

    return classification

# Example Usage (for testing purposes, remove/comment when deploying):
# if __name__ == "__main__":
#     classification = classify_with_gpt()
#     print(classification)
