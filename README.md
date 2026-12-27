# 🛒 AI Retail Shelf Monitoring

Find empty spaces on store shelves automatically using deep learning.

🔗 **Try it here:** https://ai-retail-shelf-monitoring-bzxxkhf8paoqohgfchogvr.streamlit.app

---

## 📌 The problem
When a shelf is empty, customers can't buy the product and the store loses sales. Checking every shelf by hand is slow, and gaps are easy to miss.

## 💡 The solution
This project uses a **Convolutional Neural Network (CNN)** to look at a shelf photo and mark the empty spaces. For each gap it draws:
- a **bounding box** showing where the gap is
- a **label** naming what was found
- a **confidence score** showing how sure the model is, from 0 to 1

---

## ⚙️ How it works
1. **Collect data:** shelf images with the empty spaces already marked.
2. **Clean data:** remove duplicate images.
3. **Split data:** separate the images for training, validation and testing.
4. **Train:** build two models and teach each to find gaps.
5. **Evaluate:** compare both on test images they were not trained on.
6. **Deploy:** run the models in a Streamlit web app.

---

## 🧠 The two models
The main question of this project: **does starting with a pretrained model help?**

**1. Without transfer learning (from scratch)**
A custom CNN that starts with random weights and learns everything from the shelf images alone.

**2. With transfer learning**
YOLOv8n, already trained on the large COCO dataset of everyday objects, then fine-tuned on shelf images. It starts out knowing basic features such as edges and textures.

| Setting | From scratch | Transfer learning |
|---|---|---|
| Maximum epochs | 100 | 50 |
| Early stopping patience | 20 | 15 |
| Image size | 640 | 640 |
| Batch size | 16 | 16 |

An **epoch** is one full pass through the training images. **Early stopping** ends training when the model stops improving.

---

## 🗂️ Dataset
[Empty Shelf Detection, version 15](https://universe.roboflow.com/policenta/empty-shelf-detection/dataset/15) by policenta on Roboflow Universe, licensed under CC BY 4.0.

After removing duplicates there were **1,045 images**:

| Split | Images | Used for |
|---|---|---|
| Training | 731 | Teaching the model |
| Validation | 209 | Checking progress during training |
| Test | 105 | Final comparison |

---

## 📊 Results

| Metric | What it tells you | From scratch | Transfer learning |
|---|---|---|---|
| Precision | How many detected gaps are real | 0.587 | **0.606** |
| Recall | How many real gaps are found | **0.581** | 0.568 |
| mAP@50 | Overall accuracy with a lenient box match | 0.599 | **0.606** |
| mAP@50-95 | Overall accuracy with stricter box matching | 0.258 | **0.261** |
| Mean IoU | How well predicted boxes overlap the true ones | 0.459 | **0.485** |
| Training time (min) | Time taken to train | 17.5 | **7.2** |
| Inference (ms/image) | Time to check one image | **5.1** | 5.3 |
| Model size (MB) | Storage needed | **4.6** | 6.5 |

For time and size, lower is better. For all other metrics, higher is better. Speeds were measured on a Tesla T4 GPU, so the web app runs slower.

### ✅ Conclusion
**Transfer learning is the better choice.** It trained in less than half the time and was slightly more accurate. The difference in accuracy is small, and the scratch model is smaller and has slightly higher recall.

---

## 🖥️ Using the web app
1. Open the live link.
2. Choose a **model** in the sidebar.
3. Set the **confidence** level. A lower value shows more gaps but may add false ones.
4. Choose the **input**: image, video or webcam.
5. For an image, upload a shelf photo. The app marks the gaps and shows a restock alert with the count.

---

## 🚀 Run it on your computer
```bash
git clone https://github.com/akshita-sutraye/AI-Retail-Shelf-Monitoring.git
cd AI-Retail-Shelf-Monitoring
pip install -r requirements.txt
streamlit run app.py
```

## 📁 Project files
| File | What it does |
|---|---|
| `Retail_Shelf_Monitoring.ipynb` | Prepares data, trains and compares the models |
| `app.py` | The web app |
| `scratch_best.pt` | Best scratch model |
| `transfer_best.pt` | Best transfer learning model |
| `requirements.txt` | Python libraries needed |
| `packages.txt` | System libraries needed on Streamlit Cloud |

---

## ⚠️ Limitations
- Accuracy is moderate (mAP@50 about 0.60), so some gaps may be missed or wrongly marked.
- Results may vary with lighting, camera angle and store layout.

## 🔮 Future improvements
- Train on more images from different stores
- Try a higher image resolution and a larger model
- Send automatic restock notifications to staff
