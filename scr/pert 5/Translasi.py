import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img/kimmy.jpg')

(h, w) = image.shape[:2]

tx, ty = 100, 50 

M = np.float32([[1, 0, tx], [0, 1, ty]])

translated_image = cv2.warpAffine(image, M, (w, h))

plt.subplot(1, 2, 1)
plt.title('Citra Asli')
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

plt.subplot(1, 2, 2)
plt.title('Citra Setelah Translasi')
plt.imshow(cv2.cvtColor(translated_image, cv2.COLOR_BGR2RGB))
plt.show()