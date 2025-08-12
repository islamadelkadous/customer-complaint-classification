# vision.py

from constants import AZURE_ENDPOINT, API_KEY, GPT_API_VERSION, GPT_MODEL
from openai import AzureOpenAI
import base64
import os
import json
from PIL import Image, ImageDraw, ImageFont  # Requires pip install pillow

# Function to describe the generated image and annotate issues
def describe_image(image_path, output_dir="output"):
    """
    Describes an image and identifies key visual elements related to the customer complaint.
    Annotates the original image with bounding boxes using Pillow.

    Args:
    image_path (str): The path to the image to be analyzed.

    Returns:
    str: A description of the image, including the annotated details.
    """
    client = AzureOpenAI(
        api_version=GPT_API_VERSION,
        azure_endpoint=AZURE_ENDPOINT,
        api_key=API_KEY,
    )

    # Load the image file for GPT analysis
    with open(image_path, "rb") as img_file:
        image_data = base64.b64encode(img_file.read()).decode('utf-8')
        message_content = [
            {"type": "text", "text": """Analyze the image and provide a JSON response with:
                - "description": A detailed description of the image contents, focusing on elements related to a customer complaint.
                - "bounding_boxes": A list of dictionaries, each with:
                - "label": The name of the key element (e.g., "Damaged Product").
                - "x": The accurate x-coordinate of the top-left corner (0 to image width).
                - "y": The accurate y-coordinate of the top-left corner (0 to image height).
                - "width": The width of the box.
                - "height": The height of the box.
                Estimate coordinates based on the image layout (assume image size 1024x1024 if unknown).
                Output only valid JSON."""},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_data}"}}
        ]

    # Call the GPT model to get description and bounding boxes
    response = client.chat.completions.create(
        messages=[
            {"role": "system", "content": "You are a helpful detail oriented accurate assistant."},
            {"role": "user", "content": message_content}
        ],
        max_tokens=4096,
        temperature=0.5,  # Lower temperature for structured output
        top_p=1.0,
        model=GPT_MODEL
    )

    print("GPT Response:", response.choices[0].message.content.strip()[8:-4])
    # Parse the JSON response
    try:
        result = json.loads(response.choices[0].message.content.strip()[8:-4])
        description = result.get("description", "No description available.")
        bounding_boxes = result.get("bounding_boxes", [])
    except json.JSONDecodeError:
        description = "Error parsing GPT response."
        bounding_boxes = []

    # Store the description in a text file
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/image_description.txt", "w") as text_file:
        text_file.write(description)

    # Annotate the original image with bounding boxes using Pillow
    with Image.open(image_path) as img:
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()  # Use default font; load a custom one if needed

        for box in bounding_boxes:
            x, y, width, height = box.get("x", 0), box.get("y", 0), box.get("width", 0), box.get("height", 0)
            label = box.get("label", "Key Element")
            
            # Draw bounding box (red rectangle)
            draw.rectangle([x, y, x + width, y + height], outline="red", width=3)
            
            # Add label above the box
            draw.text((x, y - 20), label, fill="red", font=font)

        # Save the annotated image
        annotated_path = os.path.join(output_dir, "annotated_image.png")
        img.save(annotated_path)

    return description

# Example Usage (for testing purposes, remove/comment when deploying):
# if __name__ == "__main__":
#     image_path = "output/generated_image.png"
#     description = describe_image(image_path)
#     if description:
#         print(description)