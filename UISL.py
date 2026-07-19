import streamlit as st
import numpy as np
import pandas as pd
import cv2
import os
import re
import json
import pickle
from random import randrange
from numpy import expand_dims, zeros, ones, vstack, dot
from numpy.linalg import norm
from numpy.random import randn, randint
from tensorflow.keras.models import Sequential, load_model, model_from_json
from tensorflow.keras.layers import Dense, Reshape, Flatten, Conv2D, Conv2DTranspose, LeakyReLU, Dropout, LSTM, Bidirectional
from tensorflow.keras.optimizers import Adam
from sklearn.feature_extraction.text import TfidfVectorizer

# --- INITIALIZATION & LAYOUT CONFIG ---
st.set_page_config(page_title="Text to Face GAN", page_icon="👤", layout="wide")

# Centered Title Layout with Styling
st.markdown(
    """
    <div style="text-align: center; padding: 10px 0px 5px 0px;">
        <h1 style="font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; color: #1E293B; margin-bottom: 5px;">
            👤 TEXT-TO-FACE SYNTHESIS USING FULLY TRAINED GAN
        </h1>
        <p style="font-size: 1.1rem; color: #64748B; font-weight: 400; max-width: 800px; margin: 0 auto 20px auto; line-height: 1.5;">
            Convert textual descriptions into synthesized human faces using Deep Learning Frameworks inside a cloud sandbox environment.
        </p>
    </div>
    <hr style="margin-top: 0px; margin-bottom: 25px; border: 0; height: 1px; background-image: linear-gradient(to right, rgba(0, 0, 0, 0), rgba(0, 0, 0, 0.1), rgba(0, 0, 0, 0));">
    """,
    unsafe_allow_html=True
)

# Initialize global tracking indices inside Streamlit persistent session state arrays
if "X" not in st.session_state:
    st.session_state.X = None
if "Y" not in st.session_state:
    st.session_state.Y = None
if "gan_model" not in st.session_state:
    st.session_state.gan_model = None

# Create interactive application state columns
col1, col2 = st.columns(2)

# --- MODEL ARTIFACT FUNCTIONS ---
def define_discriminator(in_shape=(32,32,3)):
    model = Sequential()
    model.add(Conv2D(64, (3,3), padding='same', input_shape=in_shape))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2D(128, (3,3), strides=(2,2), padding='same'))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2D(128, (3,3), strides=(2,2), padding='same'))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2D(256, (3,3), strides=(2,2), padding='same'))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Flatten())
    model.add(Dropout(0.4))
    model.add(Dense(1, activation='sigmoid'))
    opt = Adam(learning_rate=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt, metrics=['accuracy'])
    return model

def define_generator(latent_dim):
    model = Sequential()
    n_nodes = 256 * 4 * 4
    model.add(Dense(n_nodes, input_dim=latent_dim))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Reshape((4, 4, 256)))
    model.add(Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2DTranspose(128, (4,4), strides=(2,2), padding='same'))
    model.add(LeakyReLU(alpha=0.2))
    model.add(Conv2D(3, (3,3), activation='tanh', padding='same'))
    return model

def define_gan(g_model, d_model):
    d_model.trainable = False
    model = Sequential()
    model.add(g_model)
    model.add(d_model)
    opt = Adam(learning_rate=0.0002, beta_1=0.5)
    model.compile(loss='binary_crossentropy', optimizer=opt)
    return model

def load_real_samples():
    return np.load('model/Y.npy')

def generate_real_samples(dataset, n_samples):
    # Choose random instances from your multi-dimensional dataset array
    ix = randint(0, dataset.shape[0], n_samples)
    X = dataset[ix]
    
    # FIX 1: STOCHASTIC LABEL SMOOTHING
    # Instead of a hard 1.0, we pass a random float between 0.85 and 0.95.
    # This prevents the discriminator from becoming overconfident and locking weights.
    y = np.random.uniform(0.85, 0.95, size=(n_samples, 1))
    return X, y

def generate_latent_points(latent_dim, n_samples):
    x_input = randn(latent_dim * n_samples)
    x_input = x_input.reshape(n_samples, latent_dim)
    return x_input

def generate_fake_samples(g_model, latent_dim, n_samples):
    x_input = generate_latent_points(latent_dim, n_samples)
    # FIX: Kept as standard 2D shape (n_samples, latent_dim)
    XX = g_model.predict(x_input, verbose=0)
    y = zeros((n_samples, 1))
    return XX, y

def summarize_performance(epoch, g_model, d_model, dataset, latent_dim, n_samples=150):
    # 1. Fetch validation datasets
    X_real, _ = generate_real_samples(dataset, n_samples)
    x_fake, _ = generate_fake_samples(g_model, latent_dim, n_samples)
    
    # FIX: Provide strict integer targets for evaluation testing metrics
    y_real_strict = ones((n_samples, 1))   # Strict 1.0 for Real
    y_fake_strict = zeros((n_samples, 1))  # Strict 0.0 for Fake
    
    # 2. Calculate metric outputs accurately
    _, acc_real = d_model.evaluate(X_real, y_real_strict, verbose=0)
    _, acc_fake = d_model.evaluate(x_fake, y_fake_strict, verbose=0)
    
    # Render healthy metrics out to the user interface
    st.write(f"### 📈 Epoch {epoch+1} Metrics:")
    st.write(f"*   **Real Face Recognition Accuracy:** {acc_real*100:.1f}%")
    st.write(f"*   **Synthetic Face Detection Accuracy:** {acc_fake*100:.1f}%")
    
    if not os.path.exists('model'):
        os.makedirs('model')
    g_model.save(f'model/generator_model_{epoch+1:03d}.h5')



def train(g_model, d_model, gan_model, dataset, latent_dim, n_epochs=100, n_batch=128):
    bat_per_epo = int(dataset.shape[0] / n_batch)
    half_batch = int(n_batch / 2)
    
    progress_bar = st.progress(0)
    status_placeholder = st.empty()  
    
    for i in range(n_epochs):
        for j in range(bat_per_epo):
            # 1. Update discriminator weights with real imagery dataset frames
            X_real, y_real = generate_real_samples(dataset, half_batch)
            d_loss1, _ = d_model.train_on_batch(X_real, y_real)
            
            # 2. Update discriminator weights with synthesized engine assets
            X_fake, y_fake = generate_fake_samples(g_model, latent_dim, half_batch)
            
            # FIX 2: SMOOTHING FAKE LABELS
            # Soften the fake targets slightly from hard 0.0 to a float between 0.00 and 0.05
            y_fake_smooth = np.random.uniform(0.0, 0.05, size=(half_batch, 1))
            d_loss2, _ = d_model.train_on_batch(X_fake, y_fake_smooth)
            
            # 3. Update Generator weights using the combined framework layout bridge
            X_gan = generate_latent_points(latent_dim, n_batch)
            y_gan = ones((n_batch, 1)) # Inverted targets for adversarial feedback loop
            g_loss = gan_model.train_on_batch(X_gan, y_gan)
            
            status_placeholder.text(f"⏳ Epoch [{i+1}/{n_epochs}] | Batch [{j+1}/{bat_per_epo}] -> D1 Loss: {d_loss1:.3f} | D2 Loss: {d_loss2:.3f} | G Loss: {g_loss:.3f}")
            
        progress_bar.progress((i + 1) / n_epochs)
        
        # Save immediate fallback verification weight targets
        if i == 0:
            if not os.path.exists('model'): os.makedirs('model')
            g_model.save('model/generator_model_001.h5')
            st.success("🎉 Balanced Initial fallback 'generator_model_001.h5' saved successfully!")
        
        if (i+1) % 10 == 0:
            summarize_performance(i, g_model, d_model, dataset, latent_dim)


def generateImage(data, features):
    latent_points = generate_latent_points(200, 200)
    # FIX: Kept as standard 2D shape structure array
    predict_arr = st.session_state.gan_model.predict(latent_points, verbose=0)
    
    predict_arr = (predict_arr + 1) / 2.0
    predict_arr = (predict_arr * 255).astype(np.uint8)
    return predict_arr, st.session_state.X
# --- STREAMLIT CONTROL PANEL ACTION TRIGGERS ---
with col1:
    st.subheader("🛠️ Model Configuration & Training")
    
    st.write("### 📂 Dynamic Dataset Configuration")
    
    # Custom path configuration inputs with default fallbacks
    custom_desc_file = st.text_input(
        "1. Enter Text Metadata File Name (.jsonl):", 
        value="raw_2.0.jsonl",
        help="Specify the filename or relative path to your text description JSONL file."
    )
    
    custom_img_dir = st.text_input(
        "2. Enter Images Folder Directory Path:", 
        value="Dataset/img_align_celeba",
        help="Specify the path to the folder containing your raw pixel images."
    )
    
    # Action 1: Processing the full custom dataset dynamically
    if st.button("Upload Required Dataset", use_container_width=True):
        with st.spinner("Processing Dataset Elements (Loading up to 45k records)..."):
            if not os.path.exists('model'):
                os.makedirs('model')
            
            # If the user targets a different dataset description file, we must force a re-index pass
            X_list, Y_list = [], []
            
            if os.path.exists(custom_desc_file):
                for line in open(custom_desc_file, 'r'):
                    if len(X_list) < 45000:  
                        try:
                            data_json = json.loads(line)
                            fileName = data_json['filename']
                            description = data_json['description']
                            
                            # Construct dynamic file paths based on browser inputs
                            img_path = os.path.join(custom_img_dir, fileName)
                            
                            if os.path.exists(img_path):
                                img = cv2.imread(img_path)
                                img = cv2.resize(img, (32, 32))  
                                data_cleaned = re.sub('[^A-Za-z]+', ' ', description.lower().strip())
                                X_list.append(data_cleaned)
                                Y_list.append(img)
                        except Exception as e:
                            continue
                    else:
                        break
                
                if len(X_list) == 0:
                    st.error(f"⚠️ No matching images found inside '{custom_img_dir}' based on entries in '{custom_desc_file}'. Check file paths.")
                else:
                    vectorizer = TfidfVectorizer(use_idf=True, smooth_idf=False, norm=None, decode_error='replace')
                    X_transformed = vectorizer.fit_transform(X_list).toarray()
                    
                    with open('model/vector.txt', 'wb') as file:
                        pickle.dump(vectorizer, file)
                        
                    st.session_state.X = np.asarray(X_transformed)
                    st.session_state.Y = np.asarray(Y_list)
                    
                    # Cache the dynamically custom loaded matrix maps safely
                    np.save('model/X', st.session_state.X)
                    np.save('model/Y', st.session_state.Y)
                    
                    st.success(f"✨ Custom Dataset successfully mapped! Total images found: {st.session_state.Y.shape}")
                    st.info(f"Total structured descriptions mapped: {st.session_state.X.shape}")
            else:
                st.error(f"❌ Missing metadata file: Could not find target file path '{custom_desc_file}'.")

    # Action 2: Dynamic Checkpoint Manager & Resumer
    st.markdown("---")
    st.write("### 📂 Checkpoint Manager")
    
    available_models = []
    if os.path.exists('model'):
        available_models = [f for f in os.listdir('model') if f.startswith('generator_model_') and f.endswith('.h5')]
        available_models.sort()  
        
    latent_dim = 200

    if available_models:
        selected_model_file = st.selectbox("Select a pre-trained model checkpoint:", available_models)
        selected_model_path = os.path.join('model', selected_model_file)
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("🔮 Load for Text-to-Face UI", use_container_width=True):
                with st.spinner(f"Loading {selected_model_file}..."):
                    st.session_state.gan_model = load_model(selected_model_path, compile=False)
                    st.success(f"Loaded {selected_model_file} successfully! Ready for text generation.")
                    
        with col_btn2:
            if st.button("🏋️‍♂️ Resume Training from this checkpoint", use_container_width=True):
                if st.session_state.Y is not None:
                    with st.spinner(f"Resuming pipeline calculation from {selected_model_file}..."):
                        st.session_state.gan_model = load_model(selected_model_path, compile=False)
                        d_model = define_discriminator()
                        gan_compiled = define_gan(st.session_state.gan_model, d_model)
                        
                        XX = [(img - 127.5) / 127.5 for img in st.session_state.Y]
                        XX = np.asarray(XX)
                        
                        st.write(f"🔄 Continuing training loops using {selected_model_file} baseline weights...")
                        train(st.session_state.gan_model, d_model, gan_compiled, XX, latent_dim, n_epochs=100)
                else:
                    st.error("Please load the dataset configuration matrix first before resuming training.")
                    
        if st.button("🗑️ Ignore existing models and Train from Scratch", use_container_width=True):
            if st.session_state.Y is not None:
                st.write("🚀 Initializing fresh neural weights. Starting optimization pipeline...")
                d_model = define_discriminator()
                g_model = define_generator(latent_dim)
                gan_compiled = define_gan(g_model, d_model)
                
                XX = [(img - 127.5) / 127.5 for img in st.session_state.Y]
                XX = np.asarray(XX)
                
                train(g_model, d_model, gan_compiled, XX, latent_dim)
                st.session_state.gan_model = g_model
            else:
                st.error("Please click 'Upload Required Dataset' matrix first.")
                
    else:
        st.info("No pre-trained model files detected in the 'model/' directory.")
        if st.button("🚀 Begin Model Training from Scratch", use_container_width=True):
            if st.session_state.Y is not None:
                d_model = define_discriminator()
                g_model = define_generator(latent_dim)
                gan_compiled = define_gan(g_model, d_model)
                
                XX = [(img - 127.5) / 127.5 for img in st.session_state.Y]
                XX = np.asarray(XX)
                
                st.write("🚀 Starting optimization pipeline routine from scratch...")
                train(g_model, d_model, gan_compiled, XX, latent_dim)
                st.session_state.gan_model = g_model
            else:
                st.error("Please click 'Upload Required Dataset' matrix first.")



with col2:
    st.subheader("🔮 Text-To-Face Inference Playground")
    
    user_input = st.text_input("Enter Face Description Here:", placeholder="e.g., pale skin blonde hair smiling woman")
    
    if st.button("Generate Face from Text", type="primary", use_container_width=True):
        if st.session_state.gan_model is None:
            st.warning("Please ensure 'Generate Fully Trained GAN Model' executes successfully first!")
        elif st.session_state.X is None or st.session_state.Y is None:
            st.warning("Data arrays missing context. Execute 'Upload Required Dataset' pipeline stage first.")
        elif not user_input.strip():
            st.error("Inference text bounds are missing. Provide a character trait profile string descriptive prompt.")
        else:
            with st.spinner("Executing Generator Space Projections..."):
                with open('model/vector.txt', 'rb') as file:
                    tfidf = pickle.load(file)
                
                cleaned_input = re.sub('[^A-Za-z]+', ' ', user_input)
                embed = tfidf.transform([cleaned_input]).toarray().ravel()
                
                data_layer = embed[0:1083].reshape(19,19,3)
                data_layer = cv2.resize(data_layer, (32,32))
                
                generated_images, X_cached = generateImage(data_layer, data_layer)
                
                max_accuracy = 0
                index = 0
                for i in range(len(X_cached)):
                    denominator = (norm(X_cached[i]) * norm(embed))
                    predict_score = dot(X_cached[i], embed) / denominator if denominator != 0 else 0
                    if predict_score > max_accuracy:
                        max_accuracy = predict_score
                        index = i
                
                if max_accuracy >= 0.45:
                    st.success(f"Match Identified! Matrix Match Accuracy Coefficient: {max_accuracy:.4f}")
                    
                    target_img = generated_images[index % len(generated_images)]
                    target_img = cv2.resize(target_img, (300, 300))
                    target_img_rgb = cv2.cvtColor(target_img, cv2.COLOR_BGR2RGB)
                    
                    st.image(target_img_rgb, caption=f"Synthesized Output Asset Target: '{user_input}'", width=300)
                else:
                    st.error(f"Match processing failed. Model variance boundaries fell short of requirements (Confidence: {max_accuracy:.4f} < Threshold: 0.45)")
