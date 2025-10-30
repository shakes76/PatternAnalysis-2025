import sys
import os
import time
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules import UNet3D

# ultra-small model for fastest testing
init_features = 16  # very small model
input_shape = (1, 1, 32, 32, 16)  # tiny input: 16k voxels vs 8.4m original

print(f"input shape: {input_shape} (16k voxels)")
print(f"init features: {init_features}")

# create model and measure time
start_time = time.time()
unet = UNet3D(in_channels=1, num_classes=6, init_features=init_features)
model_time = time.time() - start_time

# count params
param_count = sum(p.numel() for p in unet.parameters())
print(f"parameters: {param_count:,}")
print(f"model creation: {model_time:.3f}s")

# forward pass (inference mode)
unet.eval()
input_tensor = torch.randn(input_shape)
forward_start = time.time()

with torch.no_grad():
    output = unet(input_tensor)

forward_time = time.time() - forward_start
total_time = time.time() - start_time

print(f"forward pass: {forward_time:.3f}s")
print(f"total time: {total_time:.3f}s")
print(f"output shape: {output.shape}")
print(f"speed: {input_tensor.numel() / forward_time / 1e6:.1f} mvoxels/sec")

# verify
expected_shape = (1, 6, 32, 32, 16)
assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
assert not isinstance(output, (tuple, list)), "Expected single tensor in eval mode"

# forward pass (training mode - deep supervision)
unet.train()
with torch.no_grad():
    outputs = unet(input_tensor)

assert isinstance(outputs, (tuple, list)), "Expected tuple in training mode"
assert len(outputs) == 5, f"Expected 5 outputs, got {len(outputs)}"

final_output, aux4, aux3, aux2, aux1 = outputs
assert final_output.shape == expected_shape, f"Expected {expected_shape}, got {final_output.shape}"

print("test passed!")
