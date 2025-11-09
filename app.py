from flask import Flask, render_template, request, url_for
import os
from werkzeug.utils import secure_filename
import tensorflow_hub as hub
import tensorflow as tf
from PIL import Image
import numpy as np
from datetime import datetime  # Import for unique filenames

app = Flask(__name__)

# Load the pre-trained model
model = hub.load('https://tfhub.dev/google/magenta/arbitrary-image-stylization-v1-256/2')

# Define upload folder for user-uploaded images
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Define path for saving the stylized output in Downloads folder
DOWNLOAD_FOLDER = r"C:\Users\hitha\Downloads"

@app.route('/')
def index():
    return render_template('index.html', content_image_url=None, style_image_url=None, stylized_image_url=None)

@app.route('/process_images', methods=['POST'])
def process_images():
    if 'contentImage' not in request.files or 'styleImage' not in request.files:
        return "No file part in the request", 400

    content_file = request.files['contentImage']
    style_file = request.files['styleImage']

    if content_file.filename == '' or style_file.filename == '':
        return "No selected file", 400

    # Save uploaded images in static/uploads
    content_filename = secure_filename(content_file.filename)
    style_filename = secure_filename(style_file.filename)
    
    content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
    style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)

    content_file.save(content_path)
    style_file.save(style_path)

    # Preprocess images
    content_image = load_image(content_path)
    style_image = load_image(style_path)

    # Perform style transfer
    stylized_image = model(tf.constant(content_image), tf.constant(style_image))[0]

    # Generate unique filename for each stylized image
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  # Create a timestamp
    stylized_filename = f'stylized_image_{timestamp}.jpg'  # Unique filename
    stylized_image_download_path = os.path.join(DOWNLOAD_FOLDER, stylized_filename)

    # Save stylized image in Downloads folder
    save_image(stylized_image[0], stylized_image_download_path)

    # Save stylized image in static/uploads for display
    stylized_image_static_path = os.path.join(app.config['UPLOAD_FOLDER'], stylized_filename)
    save_image(stylized_image[0], stylized_image_static_path)

    # Pass correct URLs to template
    return render_template(
        'index.html',
        content_image_url=url_for('static', filename=f'uploads/{content_filename}'),
        style_image_url=url_for('static', filename=f'uploads/{style_filename}'),
        stylized_image_url=url_for('static', filename=f'uploads/{stylized_filename}')
    )

def load_image(image_path):
    max_dim = 512
    img = Image.open(image_path)
    long = max(img.size)
    scale = max_dim / long
    img = img.resize((round(img.size[0] * scale), round(img.size[1] * scale)), Image.Resampling.LANCZOS)
    img = np.array(img)
    img = img.astype(np.float32)[np.newaxis, ...] / 255.0
    return img

def save_image(img, image_path):
    img = (img * 255).numpy().astype(np.uint8)
    Image.fromarray(img).save(image_path)

if __name__ == '__main__':
    app.run(debug=True)
