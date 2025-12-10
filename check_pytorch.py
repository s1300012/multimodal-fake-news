import torch

print("Torch version:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
x = torch.rand(3, 3, device=device)
print("Device:", x.device)
print(x)
