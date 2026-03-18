import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import os

class VLMIntegration:
    def __init__(self, model_name='openai/clip-vit-base-patch32'):
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def batch_infer(self, image_paths, prompts):
        results = []
        for img_path in image_paths:
            try:
                if not os.path.exists(img_path):
                    print(f"Warning: Image not found: {img_path}")
                    results.append(None)
                    continue
                    
                image = Image.open(img_path).convert('RGB')
                inputs = self.processor(text=prompts, images=image, return_tensors="pt", padding=True)
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1)
                results.append(probs.detach().cpu().numpy())
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                results.append(None)
        return results

# Example usage
if __name__ == '__main__':
    # Example image paths and prompts
    image_paths = [os.path.join('..', 'data', 'example1.jpg'), os.path.join('..', 'data', 'example2.jpg')]
    prompts = ["Describe the person in this image.", "What is the gender of the person?"]
    vlm = VLMIntegration()
    results = vlm.batch_infer(image_paths, prompts)
    print(results)