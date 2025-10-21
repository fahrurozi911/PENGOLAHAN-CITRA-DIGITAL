import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage import img_as_float
from skimage.segmentation import active_contour

img = cv2.imread('img/sidikjari.jpg') 
img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

img_float = img_as_float(img_gray)

s = np.linspace(0, 2*np.pi, 400)
x = 100 + 50 * np.cos(s)  
y = 100 + 50 * np.sin(s)  
init = np.array([x, y]).T  

snake = active_contour(img_float, init, alpha=0.015, beta=10, max_num_iter=2500)

plt.figure(figsize=(8, 6))
plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title('Citra Asli')
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(img_gray, cmap='gray')
plt.plot(init[:, 0], init[:, 1], '--r', lw=3)  
plt.plot(snake[:, 0], snake[:, 1], '-b', lw=3)  
plt.title('Active Contour Segmentation')
plt.axis('off')
plt.show()