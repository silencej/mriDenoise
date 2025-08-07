# -*- coding: utf-8 -*-
"""
MRI Denoising using a Conditional Generative Adversarial Network (cGAN).

This script implements a cGAN for denoising MRI images. The architecture is
designed to minimize hallucinations and preserve important structural details.

Generator: U-Net architecture. The skip connections in the U-Net are crucial
           for passing low-level image details from the downsampling path to
           the upsampling path, which helps in reconstructing a clean image
           without losing critical information.

Discriminator: PatchGAN architecture. Instead of classifying the entire image
               as real or fake, the PatchGAN classifies N x N patches. This
               encourages the generator to produce realistic high-frequency
               details and penalizes unrealistic artifacts locally.

Loss Functions:
- Adversarial Loss: The standard GAN loss to make the generated images
  indistinguishable from real ones.
- L1 Loss (Mean Absolute Error): This is a critical component. It is added
  to the generator's loss to enforce that the generated (denoised) image is
  not just plausible, but also a close pixel-wise reconstruction of the
  ground truth clean image. This significantly reduces hallucinations.
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, initializers
import numpy as np
import matplotlib.pyplot as plt
import os
import time

# --- Configuration ---
# Adjust these parameters based on your dataset and system capabilities.
DATASET_PATH = 'mri_data' # Create this directory and place your data inside
EPOCHS = 150
BATCH_SIZE = 1
IMG_WIDTH = 256
IMG_HEIGHT = 256
IMG_CHANNELS = 1 # MRI scans are typically grayscale
BUFFER_SIZE = 400
LAMBDA = 100 # Weight for the L1 loss term in the generator's loss

# --- Data Loading and Preprocessing ---
# This is a placeholder for your data loading pipeline.
# The pipeline should load pairs of (noisy_image, clean_image).
# For this example, we will generate synthetic data.

def generate_synthetic_data(num_samples=100, height=256, width=256):
    """
    Generates simple geometric shapes as clean images and adds noise.
    This function simulates a dataset of (noisy, clean) MRI image pairs.
    In a real application, you would replace this with your actual data loader.
    """
    print("Generating synthetic data...")
    clean_images = np.zeros((num_samples, height, width, 1), dtype=np.float32)
    noisy_images = np.zeros((num_samples, height, width, 1), dtype=np.float32)

    for i in range(num_samples):
        # Create a clean image with a random shape (rectangle or circle)
        img = np.zeros((height, width), dtype=np.float32)
        shape_type = np.random.choice(['rect', 'circle'])
        if shape_type == 'rect':
            x0, y0 = np.random.randint(30, height - 60, 2)
            w, h = np.random.randint(30, 60, 2)
            img[y0:y0+h, x0:x0+w] = 1.0
        else: # circle
            center_x, center_y = np.random.randint(50, height - 100, 2)
            radius = np.random.randint(20, 50)
            y, x = np.ogrid[-center_y:height-center_y, -center_x:width-center_x]
            mask = x*x + y*y <= radius*radius
            img[mask] = 1.0
        
        clean_images[i, :, :, 0] = img
        
        # Add Gaussian noise to create the noisy version
        noise = np.random.normal(0, 0.25, (height, width))
        noisy_img = img + noise
        noisy_images[i, :, :, 0] = np.clip(noisy_img, 0.0, 1.0)

    print(f"Generated {num_samples} synthetic image pairs.")
    return noisy_images, clean_images

def load_and_preprocess_image(noisy_path, clean_path):
    """Loads and preprocesses a single image pair."""
    noisy_image = tf.io.read_file(noisy_path)
    noisy_image = tf.image.decode_png(noisy_image, channels=IMG_CHANNELS)
    noisy_image = tf.cast(noisy_image, tf.float32)

    clean_image = tf.io.read_file(clean_path)
    clean_image = tf.image.decode_png(clean_image, channels=IMG_CHANNELS)
    clean_image = tf.cast(clean_image, tf.float32)

    # Normalize images to the range [-1, 1]
    noisy_image = (noisy_image / 127.5) - 1
    clean_image = (clean_image / 127.5) - 1

    return noisy_image, clean_image

def create_dataset(noisy_dir, clean_dir):
    """Creates a TensorFlow dataset from image directories."""
    noisy_paths = sorted([os.path.join(noisy_dir, fname) for fname in os.listdir(noisy_dir)])
    clean_paths = sorted([os.path.join(clean_dir, fname) for fname in os.listdir(clean_dir)])
    
    dataset = tf.data.Dataset.from_tensor_slices((noisy_paths, clean_paths))
    dataset = dataset.map(load_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
    return dataset

# --- Generator (U-Net) ---

def downsample(filters, size, apply_batchnorm=True):
    """Downsampling block for the generator."""
    initializer = tf.random_normal_initializer(0., 0.02)
    result = tf.keras.Sequential()
    result.add(
        layers.Conv2D(filters, size, strides=2, padding='same',
                      kernel_initializer=initializer, use_bias=False))
    if apply_batchnorm:
        result.add(layers.BatchNormalization())
    result.add(layers.LeakyReLU())
    return result

def upsample(filters, size, apply_dropout=False):
    """Upsampling block for the generator."""
    initializer = tf.random_normal_initializer(0., 0.02)
    result = tf.keras.Sequential()
    result.add(
        layers.Conv2DTranspose(filters, size, strides=2,
                               padding='same',
                               kernel_initializer=initializer,
                               use_bias=False))
    result.add(layers.BatchNormalization())
    if apply_dropout:
        result.add(layers.Dropout(0.5))
    result.add(layers.ReLU())
    return result

def Generator():
    """Defines the U-Net based Generator model."""
    inputs = layers.Input(shape=[IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS])

    # Downsampling path (encoder)
    down_stack = [
        downsample(64, 4, apply_batchnorm=False),  # (bs, 128, 128, 64)
        downsample(128, 4),  # (bs, 64, 64, 128)
        downsample(256, 4),  # (bs, 32, 32, 256)
        downsample(512, 4),  # (bs, 16, 16, 512)
        downsample(512, 4),  # (bs, 8, 8, 512)
        downsample(512, 4),  # (bs, 4, 4, 512)
        downsample(512, 4),  # (bs, 2, 2, 512)
    ]

    # Upsampling path (decoder)
    up_stack = [
        upsample(512, 4, apply_dropout=True),  # (bs, 4, 4, 1024)
        upsample(512, 4, apply_dropout=True),  # (bs, 8, 8, 1024)
        upsample(512, 4, apply_dropout=True),  # (bs, 16, 16, 1024)
        upsample(256, 4),  # (bs, 32, 32, 512)
        upsample(128, 4),  # (bs, 64, 64, 256)
        upsample(64, 4),   # (bs, 128, 128, 128)
    ]

    initializer = tf.random_normal_initializer(0., 0.02)
    last = layers.Conv2DTranspose(IMG_CHANNELS, 4,
                                  strides=2,
                                  padding='same',
                                  kernel_initializer=initializer,
                                  activation='tanh')  # (bs, 256, 256, 1)

    x = inputs
    skips = []
    for down in down_stack:
        x = down(x)
        skips.append(x)

    skips = reversed(skips[:-1])

    for up, skip in zip(up_stack, skips):
        x = up(x)
        x = layers.Concatenate()([x, skip])

    x = last(x)

    return Model(inputs=inputs, outputs=x)

# --- Discriminator (PatchGAN) ---

def Discriminator():
    """Defines the PatchGAN Discriminator model."""
    initializer = tf.random_normal_initializer(0., 0.02)

    inp = layers.Input(shape=[IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS], name='input_image')
    tar = layers.Input(shape=[IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS], name='target_image')

    x = layers.concatenate([inp, tar])  # (bs, 256, 256, channels*2)

    down1 = downsample(64, 4, False)(x)  # (bs, 128, 128, 64)
    down2 = downsample(128, 4)(down1)  # (bs, 64, 64, 128)
    down3 = downsample(256, 4)(down2)  # (bs, 32, 32, 256)

    zero_pad1 = layers.ZeroPadding2D()(down3)  # (bs, 34, 34, 256)
    conv = layers.Conv2D(512, 4, strides=1,
                         kernel_initializer=initializer,
                         use_bias=False)(zero_pad1)  # (bs, 31, 31, 512)

    batchnorm1 = layers.BatchNormalization()(conv)
    leaky_relu = layers.LeakyReLU()(batchnorm1)
    zero_pad2 = layers.ZeroPadding2D()(leaky_relu)  # (bs, 33, 33, 512)

    last = layers.Conv2D(1, 4, strides=1,
                         kernel_initializer=initializer)(zero_pad2)  # (bs, 30, 30, 1)

    return Model(inputs=[inp, tar], outputs=last)

# --- Loss Functions and Optimizers ---
loss_object = tf.keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(disc_real_output, disc_generated_output):
    real_loss = loss_object(tf.ones_like(disc_real_output), disc_real_output)
    generated_loss = loss_object(tf.zeros_like(disc_generated_output), disc_generated_output)
    total_disc_loss = real_loss + generated_loss
    return total_disc_loss

def generator_loss(disc_generated_output, gen_output, target):
    gan_loss = loss_object(tf.ones_like(disc_generated_output), disc_generated_output)
    # Mean Absolute Error (L1 Loss)
    l1_loss = tf.reduce_mean(tf.abs(target - gen_output))
    total_gen_loss = gan_loss + (LAMBDA * l1_loss)
    return total_gen_loss, gan_loss, l1_loss

generator_optimizer = optimizers.Adam(2e-4, beta_1=0.5)
discriminator_optimizer = optimizers.Adam(2e-4, beta_1=0.5)

# --- Checkpointing ---
checkpoint_dir = './training_checkpoints'
checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")

# --- Training Step ---
@tf.function
def train_step(input_image, target, generator, discriminator, checkpoint):
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        gen_output = generator(input_image, training=True)

        disc_real_output = discriminator([input_image, target], training=True)
        disc_generated_output = discriminator([input_image, gen_output], training=True)

        gen_total_loss, gen_gan_loss, gen_l1_loss = generator_loss(disc_generated_output, gen_output, target)
        disc_loss = discriminator_loss(disc_real_output, disc_generated_output)

    generator_gradients = gen_tape.gradient(gen_total_loss, generator.trainable_variables)
    discriminator_gradients = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    generator_optimizer.apply_gradients(zip(generator_gradients, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(discriminator_gradients, discriminator.trainable_variables))
    
    return gen_total_loss, disc_loss

# --- Image Generation for Visualization ---
def generate_images(model, test_input, tar, epoch):
    prediction = model(test_input, training=True)
    plt.figure(figsize=(15, 5))

    display_list = [test_input[0], tar[0], prediction[0]]
    title = ['Input Image', 'Ground Truth', 'Predicted Image']

    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.title(title[i])
        # Getting the pixel values in the [0, 1] range to plot.
        plt.imshow(display_list[i] * 0.5 + 0.5, cmap='gray')
        plt.axis('off')
    
    if not os.path.exists('training_images'):
        os.makedirs('training_images')
    plt.savefig(f'training_images/image_at_epoch_{epoch:04d}.png')
    plt.close()

# --- Main Training Loop ---
def fit(train_ds, epochs, test_ds):
    generator = Generator()
    discriminator = Discriminator()
    checkpoint = tf.train.Checkpoint(generator_optimizer=generator_optimizer,
                                     discriminator_optimizer=discriminator_optimizer,
                                     generator=generator,
                                     discriminator=discriminator)

    # Restore latest checkpoint if exists
    latest_ckpt = tf.train.latest_checkpoint(checkpoint_dir)
    if latest_ckpt:
        print(f"Restoring from checkpoint: {latest_ckpt}")
        checkpoint.restore(latest_ckpt)
    
    for epoch in range(epochs):
        start = time.time()
        
        # Get one example from the test set for visualization
        example_input, example_target = next(iter(test_ds.take(1)))

        print(f"Epoch {epoch + 1}/{epochs}")
        
        for n, (input_image, target) in train_ds.enumerate():
            gen_loss, disc_loss = train_step(input_image, target, generator, discriminator, checkpoint)
            if (n + 1) % 100 == 0:
                print(f"  Batch {n + 1}: Gen Loss={gen_loss.numpy():.4f}, Disc Loss={disc_loss.numpy():.4f}")

        # Save a sample image
        generate_images(generator, example_input, example_target, epoch + 1)

        # Save the model every 20 epochs
        if (epoch + 1) % 20 == 0:
            checkpoint.save(file_prefix=checkpoint_prefix)

        print(f'Time for epoch {epoch + 1} is {time.time()-start:.2f} sec\n')

    checkpoint.save(file_prefix=checkpoint_prefix)


if __name__ == '__main__':
    # Check if a real dataset path is provided and exists
    noisy_dir = os.path.join(DATASET_PATH, 'noisy')
    clean_dir = os.path.join(DATASET_PATH, 'clean')

    if os.path.exists(noisy_dir) and os.path.exists(clean_dir):
        print("Found real dataset. Creating training and test sets.")
        dataset = create_dataset(noisy_dir, clean_dir)
        # Splitting the dataset (e.g., 80% train, 20% test)
        # This is a simple split, for larger datasets consider tf.data.experimental.cardinality
        dataset_size = len(list(dataset))
        train_size = int(0.8 * dataset_size)
        
        train_dataset = dataset.take(train_size)
        test_dataset = dataset.skip(train_size)

    else:
        print("Real dataset not found. Using synthetic data.")
        print(f"Please create the following directories for your data: '{noisy_dir}' and '{clean_dir}'")
        
        # Generate synthetic data
        noisy_images, clean_images = generate_synthetic_data(num_samples=500)
        
        # Normalize to [-1, 1]
        noisy_images = (noisy_images * 2) - 1
        clean_images = (clean_images * 2) - 1

        # Create TensorFlow datasets
        train_dataset = tf.data.Dataset.from_tensor_slices((noisy_images, clean_images))
        train_dataset = train_dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
        
        # For synthetic data, we can just use the same dataset for testing visualization
        test_dataset = train_dataset.take(5)

    fit(train_dataset, EPOCHS, test_dataset)
    print("Training complete.")

