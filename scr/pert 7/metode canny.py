import cv2
import numpy as np 
import matplotlib.pyplot as plt

image = cv2.imread("img/bunga.jpg", cv2.IMREAD_GRAYSCALE)

edges = cv2.Canny(image, threshold1=100, threshold2=200)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Citra Asli')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(edges, cmap='gray')
plt.title('Deteksi Tepi Canny')
plt.axis('off')

plt.show()