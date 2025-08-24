# Garment Classifier 

This project is an AI-powered clothing image classifier using **PyTorch + Gradio**.  
It predicts clothing categories from grayscale images (based on Fashion-MNIST dataset).

## Categories
- T-shirt
- Trouser
- Pullover
- Dress
- Coat
- Sandal
- Shirt
- Sneaker
- Bag
- Ankle Boot

## Files
- `app.py` → Gradio app for deployment
- `model.pt` → Trained model weights
- `requirements.txt` → Dependencies

## Run Locally
```bash
git clone https://github.com/your-username/garment-classifier.git
cd garment-classifier
pip install -r requirements.txt
python app.py
