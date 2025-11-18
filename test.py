import tensorflow as tf

# Check if TensorFlow can see the GPU
gpu_devices = tf.config.list_physical_devices('GPU')
if gpu_devices:
    print(f"TensorFlow has found {len(gpu_devices)} GPU(s):")
    for device in gpu_devices:
        print(f"- {device}")
else:
    print("TensorFlow did NOT find any GPUs.")
    print("Please check your NVIDIA driver, CUDA, and cuDNN installation.")