import cv2
import matplotlib.pyplot as plt

# Fotoğrafı oku
frame = cv2.imread("images/test.png")

# Gri tonlamaya çevir
gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

# Yan yana göster
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
plt.title("Orijinal")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Gri tonlama")
plt.axis("off")

plt.show()