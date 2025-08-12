# dalle.py

import os
import requests
from openai import AzureOpenAI
from constants import AZURE_ENDPOINT, API_KEY, DALL_E_API_VERSION, DALL_E_MODEL

# Function to generate an image representing the customer complaint


def generate_image(transcription, output_dir="output"):
    """
    Generates an image based on a prompt using OpenAI's DALL-E model.

    Returns:
    str: The path to the generated image.
    """

    client = AzureOpenAI(
            api_version=DALL_E_API_VERSION,
            azure_endpoint=AZURE_ENDPOINT,
            api_key=API_KEY,
        )
    # TODO: Create a prompt to represent the customer complaint.

    prompt = f"""Create a detailed and expressive digital illustration that visually
      represents the core issue of a customer complaint from an e-commerce company.
      The scene should be set in a modern online shopping environment, incorporating
      relevant elements such as a delivery truck, product packaging, a computer screen,
      or a payment interface, depending on the complaint's focus. Use a realistic yet
      slightly stylized art style with vibrant colors to emphasize the emotional tone
      (e.g., frustration, urgency). Include symbolic elements to highlight the complaint'
      key details, such as a broken product, a delayed shipment notice, or a confused
      customer service avatar. The composition should be clear and engaging, suitable
      for use by support agents to quickly understand and address the issue. Insert
      the specific customer complaint transcript here: {transcription}"""

    # TODO: Call the DALL-E model to generate an image based on the prompt.

    response = client.images.generate(
            prompt=prompt,
            n=1,
            size="1024x1024",
            model=DALL_E_MODEL,
            output_format="png",
            quality="hd"  # Ensure high-quality image generation
        )
    
    # TODO: Download the generated image and save it locally.

    image_url = response.data[0].url

    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Define the local file path for the image
    image_path = os.path.join(output_dir, "generated_image.png")

    # Download and save the image locally
    with requests.get(image_url, stream=True) as r:
        r.raise_for_status()
        with open(image_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

    return image_path

# Example Usage (for testing purposes, remove/comment when deploying):
# if __name__ == "__main__":
#     image_path = generate_image()
#     print(f"Generated image saved at: {image_path}")
