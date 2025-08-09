# PDF Processing Library
import fitz  # PyMuPDF - Library for reading, writing, and manipulating PDF documents

# LangChain Document Processing
from langchain_core.documents import Document  # Base document class for storing text and metadata

# CLIP Model for Vision-Language Tasks
from transformers import CLIPProcessor, CLIPModel  # OpenAI's CLIP model for understanding images and text together
from PIL import Image  # Python Imaging Library for image manipulation and processing

# PyTorch for Deep Learning
import torch  # Core PyTorch library for tensor operations and neural networks

PyTorch here isn't being used to build or train neural networks from scratch. Instead, it's serving as the underlying infrastructure for the pre-trained CLIP model. Specifically:

Tensor Operations: CLIP model outputs are PyTorch tensors (similar to NumPy arrays but optimized for deep learning)
GPU Acceleration: If available, PyTorch can run CLIP computations on GPU for faster processing
Model Backend: The transformers library uses PyTorch as its backend to run the CLIP model
Data Flow: Images and text get converted to PyTorch tensors, processed by CLIP, and output as tensors

What you'll likely see in the actual code:

torch.no_grad() - to disable gradient computation when just doing inference
Tensor operations like .to(device) to move data to GPU
Converting between PyTorch tensors and NumPy arrays

So while my original comment mentioned "neural networks," PyTorch here is more about providing the computational foundation for running an existing pre-trained model rather than building new networks. It's the engine that makes CLIP work efficiently, especially with mathematical operations on large arrays of numbers (embeddings, image pixels, etc.).

# Numerical Computing
import numpy as np  # NumPy for numerical array operations and mathematical functions

# LangChain Chat Models and Prompting
from langchain.chat_models import init_chat_model  # Initialize chat models (like GPT, Claude, etc.)
from langchain.prompts import PromptTemplate  # Template system for creating structured prompts
from langchain.schema.messages import HumanMessage  # Message format for human inputs in chat

# Similarity Calculations
from sklearn.metrics.pairwise import cosine_similarity  # Calculate cosine similarity between vectors

# System and Encoding Utilities
import os  # Operating system interface for file/directory operations
import base64  # Encode/decode binary data to/from base64 strings
import io  # Input/output operations, especially for handling byte streams

# Text Processing and Vector Storage
from langchain.text_splitter import RecursiveCharacterTextSplitter  # Split large texts into smaller chunks
from langchain_community.vectorstores import FAISS  # Facebook AI Similarity Search - vector database for embeddings

"""
Overall Purpose Analysis:
This code appears to be setting up a multimodal AI pipeline that can:
1. Extract text and images from PDF documents (fitz)
2. Process images using CLIP model for vision-language understanding
3. Split text into manageable chunks for processing
4. Store and search embeddings using FAISS vector database
5. Use chat models for conversational AI interactions
6. Calculate similarity between different pieces of content

Common use cases:
- Multimodal document question-answering system
- PDF content analysis with both text and image understanding
- Retrieval-Augmented Generation (RAG) system with visual components
- Document similarity search and clustering
"""


### CLIP Model Setup

# Environment Configuration
import os  # Access operating system environment variables
from dotenv import load_dotenv  # Load environment variables from .env file
load_dotenv()  # Read variables from .env file into environment

# Set OpenAI API key for potential use with other OpenAI services
# Note: This is for OpenAI API calls, not for the CLIP model itself
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")  # type: ignore

### Initialize the CLIP Model for unified embeddings

# Load pre-trained CLIP model - converts images and text into same vector space
# "openai/clip-vit-base-patch32" is a specific CLIP variant:
# - Vision Transformer (ViT) architecture 
# - Base size model (good balance of speed vs accuracy)
# - Processes images as 32x32 pixel patches
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")

# Load corresponding processor - handles preprocessing of images and text
# Resizes images, tokenizes text, normalizes data for the model
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Set model to evaluation mode (inference only, no training)
# Disables dropout, batch normalization training behavior
# Essential for consistent, reproducible results during inference
clip_model.eval()

"""
What this setup accomplishes:
- CLIP model can process both images and text
- Outputs embeddings in the same vector space (512 dimensions)
- Images and text with similar meaning will have similar embeddings
- Enables cross-modal similarity search (find images using text queries, etc.)
- Model is ready for inference tasks like image-text matching, similarity search

Key Points Explained:

Environment Setup: The code loads environment variables (like API keys) from a .env file, which is a security best practice for keeping secrets out of your code.
OpenAI API Key: This is set up for potential use with other OpenAI services (like GPT models), but it's not needed for CLIP itself since CLIP runs locally.
CLIP Model Choice: "openai/clip-vit-base-patch32" is a specific variant:

Vision Transformer (ViT): Uses transformer architecture for images
Base: Medium-sized model (good speed/accuracy balance)
Patch32: Divides images into 32×32 pixel patches for processing


Processor vs Model:

Processor: Prepares your raw data (resizes images, tokenizes text)
Model: Does the actual AI computation to create embeddings


.eval() Mode: Crucial for inference - ensures the model behaves consistently and doesn't accidentally update its weights.

End Result: You now have a CLIP system that can take any image or text, convert it into a 512-dimensional vector, and these vectors can be compared to find similarities between images and text across modalities.

-----------------------------------------------


(.venv) C:\Continuous Learning\LangchainAndLangraph-KrishNaik>"C:/Continuous Learning/LangchainAndLangraph-KrishNaik/.venv/Scripts/python.exe" "c:/Continuous Learning/LangchainAndLangraph-KrishNaik/Agentic-LanggraphCrash-course-main/Agentic-LanggraphCrash-course-main/4-Multimodal/multi-modal-rag.py"
Using a slow image processor as `use_fast` is unset and a slow processor was saved with this model. `use_fast=True` will be the default behavior in v4.52, 
even if the model was saved with a slow processor. This will result in minor differences in outputs. You'll still be able to use a slow processor with `use_fast=False`.
All documents:
[Document(metadata={'page': 0, 'type': 'image', 'image_id': 'page_0_img_0'}, page_content='[Image: page_0_img_0]')]
[[ 5.28201498e-02 -2.89469007e-02  1.74309891e-02  1.63369700e-02
  -1.54654654e-02 -6.71127513e-02  5.69875631e-03  2.18463317e-02
   1.79283340e-02 -7.02593150e-03  3.55944559e-02 -2.55849771e-02
  -6.82959184e-02 -2.21476089e-02  7.15988129e-02 -1.72400270e-02
   1.57150887e-02  3.98888849e-02  3.23393233e-02  1.73584279e-02
   2.27170661e-02  1.59402117e-02  7.85336122e-02  7.15073291e-03
  -2.01934334e-02 -5.54872863e-03 -5.19220307e-02 -4.58653718e-02
   2.47849543e-02 -5.68413809e-02 -3.35447043e-02  3.35388407e-02
  -7.93424174e-02 -2.17708778e-02  6.61627054e-02  1.16499867e-02
   9.84100252e-03 -1.25356400e-02  4.77251634e-02  6.43127859e-02
  -3.35624777e-02 -5.01667820e-02 -1.99911613e-02  8.53948109e-03
  -3.21982130e-02  3.85400956e-03  1.26791745e-02 -3.87840122e-02
   1.57577060e-02  1.03086233e-02  7.09600300e-02  2.85867453e-02
   1.84890628e-02 -3.91344018e-02 -6.58679847e-03 -2.98975892e-02
  -6.30583800e-03 -3.08233639e-03 -4.15499471e-02  8.25328752e-02
  -9.40152034e-02  7.15690702e-02  3.45268697e-02 -1.24099422e-02
  -1.18261939e-02  5.18359654e-02 -6.12958744e-02 -1.36278495e-02
  -6.66862680e-03  1.33217480e-02 -4.58172075e-02 -5.58411516e-03
  -8.18797201e-02  2.74488959e-03  4.53055762e-02 -3.91195118e-02
  -3.11953928e-02 -5.42178601e-02 -8.13572761e-03 -8.19108188e-02
  -2.06156410e-02  2.18037572e-02  3.48309688e-02  5.01682311e-02
   2.56847218e-02 -6.77724369e-03  6.64551780e-02 -2.05687038e-03
  -2.83202399e-02  3.82270813e-02  3.65018360e-02  3.45934592e-02
  -3.84459108e-01 -2.16600336e-02 -4.41802330e-02  2.25678459e-02
   5.02284877e-02  3.68983075e-02 -2.63384241e-03  1.93641372e-02
  -2.63152248e-03  3.89683107e-03  1.93143878e-02 -1.03901299e-02
   5.18069118e-02  2.05651261e-02 -1.27199396e-01 -2.25554109e-02
  -4.38304506e-02  5.85544556e-02  1.54178916e-03 -6.75620511e-03
  -2.08066907e-02 -2.17927210e-02  5.40724285e-02 -1.89968590e-02
  -8.62799678e-03  1.71082150e-02  7.55818374e-03 -6.68797195e-02
  -2.99453009e-02  4.93779080e-04 -2.97034588e-02 -2.65041292e-02
   3.10650039e-02  9.16308630e-03 -1.97514109e-02  2.10116841e-02
  -5.96522428e-02 -3.52309719e-02  8.51649120e-02 -2.30177399e-03
  -6.40738988e-03  7.21026585e-02  8.26565549e-03 -3.20794769e-02
   3.35899815e-02  7.87282269e-03 -2.63684010e-03 -1.17886076e-02
  -3.17658111e-02 -8.18534121e-02  1.66009944e-02  3.93467918e-02
  -1.70604475e-02  3.29444483e-02 -1.56130642e-02  7.39060482e-03
  -6.34471253e-02  3.40187475e-02 -1.48546565e-02 -7.47628063e-02
   5.24979122e-02 -4.86914963e-02 -9.18505434e-03 -3.86270098e-02
  -4.36285511e-02  5.96775068e-03  2.60059647e-02  3.10429279e-02
  -2.48727202e-02 -1.43901808e-02 -1.87258236e-02 -5.10622486e-02
  -4.60099149e-03 -5.19391783e-02 -5.86062036e-02  3.46517041e-02
   3.32881473e-02  1.43726706e-03 -3.07245087e-02 -2.08591092e-02
  -2.00603269e-02  3.88395824e-02 -1.17996382e-02 -4.09208275e-02
  -8.54374766e-02  1.62891895e-02  4.93702479e-02  6.83252737e-02
   3.13974321e-02 -3.62515599e-02 -2.52614077e-02 -3.60778086e-02
   1.69477016e-02 -1.82619467e-02  5.39210513e-02 -1.18768532e-02
   2.71627158e-02 -9.53129772e-03  2.23751608e-02  2.41800603e-02
   1.79639589e-02 -1.04727065e-02 -6.61592856e-02 -1.73896663e-02
   2.58037504e-02  5.98170273e-02  5.44711482e-03 -2.70170290e-02
   1.29560120e-02 -3.52155305e-02  5.38866110e-02 -1.95626412e-02
  -1.82315893e-02  5.48112281e-02  1.54143209e-02  2.17825491e-02
  -3.89961489e-02  5.15924580e-02  1.36556905e-02 -5.47495857e-02
   4.33800220e-02  3.39341946e-02 -2.39490718e-02 -1.99036673e-04
   5.18728383e-02 -5.61167544e-04 -1.98345296e-02 -2.97282152e-02
   1.36050522e-01 -2.71355044e-02  2.85370369e-03 -6.85995072e-03
  -4.26667295e-02 -3.98030654e-02  3.02599259e-02  3.19269137e-03
   2.38083093e-03  3.71215865e-02  4.13184194e-03 -5.73790595e-02
  -1.04904510e-02 -2.13773940e-02 -6.38544187e-02 -2.30079964e-02
   3.22966911e-02  6.07895548e-04 -2.32409569e-03  3.30480374e-02
  -1.00956475e-02  3.14206965e-02  6.41541323e-03 -4.05689217e-02
  -5.20430505e-02  7.12989867e-02 -4.03703004e-02 -1.03572465e-01
   4.12928909e-02 -1.64480340e-02 -1.41749009e-02  7.71520892e-03
   1.62819270e-02 -4.56863735e-03 -2.21158043e-02 -4.89742262e-03
  -2.03384329e-02  5.46296909e-02 -2.03231461e-02  1.19995733e-03
   3.01321466e-02 -4.77520749e-02 -4.96925972e-02  4.25957963e-02
   6.85990229e-02 -1.54449241e-02 -5.15765436e-02 -6.81070611e-03
  -3.63682434e-02 -2.80517396e-02 -3.31809116e-03  5.54060675e-02
  -1.82694700e-02 -2.78153308e-02 -6.19434118e-02 -1.00432634e-02
   2.42223181e-02  4.56081191e-03  2.54165055e-03 -4.05381061e-02
   1.35574527e-02 -6.80027297e-03 -1.66313965e-02  2.07290016e-02
   4.41852584e-02 -1.82192903e-02 -3.12922820e-02  1.56076560e-02
  -5.51178567e-02 -1.12846624e-02 -2.22994741e-02 -3.42523791e-02
  -7.47880060e-03  9.82279330e-03  1.77619141e-02  9.06216800e-02
  -4.48196046e-02  2.63618156e-02  2.12457217e-02 -1.69148352e-02
   4.90086712e-02  1.70034953e-04 -4.55072187e-02 -1.54487547e-02
  -1.61751788e-02  2.88299024e-02 -6.62209466e-02  5.37483487e-03
   4.65898104e-02  8.03779997e-03 -3.44116837e-02 -2.64642332e-02
   7.20853284e-02  8.79337117e-02 -1.40830018e-02 -3.69650237e-02
  -4.79657948e-03  2.95678247e-02  4.12016101e-02  5.55572137e-02
   2.68792249e-02 -1.76961180e-02 -9.87742096e-02 -5.99063672e-02
  -8.69186968e-03  2.87706628e-02 -9.04477853e-03 -5.45898527e-02
  -1.23412057e-03 -7.74095058e-02 -4.36008051e-02  2.42092963e-02
  -7.75668863e-03 -7.23434612e-03  6.69272151e-03  5.48007861e-02
   7.58609995e-02 -2.66691577e-02  1.22452462e-02 -6.08764924e-02
   4.58063930e-02 -2.45587267e-02  5.05850688e-02  3.61491600e-03
   3.64177264e-02 -2.18903944e-02  3.42300497e-02 -8.78402905e-04
  -1.34421568e-02 -1.42149301e-02  4.02767211e-02  2.91493032e-02
   2.07964871e-02 -1.57252122e-02  1.64680555e-02 -1.75739266e-02
  -8.92859325e-03 -2.22381074e-02 -1.26677342e-02  4.12622839e-02
   2.21746974e-02 -5.73270209e-02 -3.79629731e-02  1.37213804e-02
  -1.20482810e-01  5.83990104e-02  4.89621870e-02  1.11619554e-01
   4.21396792e-02  3.16086672e-02 -2.63955258e-02  1.18415337e-02
   1.79890729e-02  2.74993442e-02  2.10113544e-02  1.44099984e-02
  -6.04886152e-02 -6.11626543e-03 -4.68411706e-02 -7.14524090e-03
   5.94036793e-03  3.22863609e-02  4.80204448e-03  4.34580371e-02
  -5.02960756e-02  5.37607595e-02  3.29028592e-02  3.56315542e-03
  -6.46850392e-02 -6.53889403e-02  4.81694788e-02  8.92973412e-03
   5.13658335e-04 -4.13768552e-02  1.47550013e-02 -3.80635746e-02
  -6.30386267e-03 -4.05390840e-03  2.54407451e-02  6.68738484e-02
   3.61541696e-02  5.69624305e-02  2.63534747e-02 -3.40759717e-02
  -2.82573197e-02  1.47828991e-02 -4.33198102e-02 -4.03080061e-02
   1.35783935e-02  3.52248885e-02 -7.61526749e-02 -2.71114092e-02
  -1.90547202e-02 -3.40878032e-02  2.07218472e-02  2.72022709e-02
  -4.38680872e-02 -2.84124389e-02  2.70861499e-02 -8.50250125e-02
  -2.02701315e-02 -4.66954857e-02 -1.81297921e-02 -5.59266172e-02
   7.24113593e-03 -3.68223377e-02  9.29199811e-03 -7.15780929e-02
  -3.07983339e-01 -3.81488428e-02  1.76629017e-03  2.89315637e-02
  -1.90793127e-02 -1.50890006e-02 -1.73174888e-02  1.43761719e-02
   3.52066271e-02  6.78545143e-03 -4.04624157e-02 -1.71339582e-03
   1.23046135e-04  1.96666084e-02 -1.46515863e-02 -2.93075629e-02
  -9.43263695e-02  2.94374786e-02  2.36306153e-02 -5.40001281e-02
  -8.28384981e-03 -4.14312072e-02  9.22792777e-03 -1.72731671e-02
   3.08061410e-02 -7.33285118e-03 -2.84050610e-02  2.54736803e-02
  -4.13101278e-02 -2.90292618e-03 -2.06070370e-03  1.97196752e-02
   1.17007038e-03  2.49935426e-02 -9.43335220e-02 -2.05900092e-02
   2.66060289e-02 -2.26108544e-02 -4.76262309e-02 -3.30112502e-02
   1.61034130e-02  4.56044637e-02  5.99392578e-02  4.14500106e-03
   4.74208780e-03 -5.25180623e-02 -6.78475294e-03 -6.99203461e-02
   1.72384158e-02  1.21974405e-02  1.76019445e-02 -7.11874664e-03
  -2.68032234e-02 -5.39622828e-03 -3.98691595e-02  7.16916844e-02
   2.07692068e-02 -9.65477992e-03 -9.24929380e-02 -1.63771994e-02
  -6.25788942e-02 -3.25989835e-02  3.73859592e-02 -5.15659514e-04
   7.36019015e-02 -5.05403541e-02 -8.50477489e-04  2.09879149e-02
  -4.97273840e-02  4.19877209e-02 -1.36123383e-02 -2.42299978e-02
   1.32973157e-02 -4.47150599e-03 -1.65118407e-02  2.52476092e-02
  -3.67144495e-02 -2.17635185e-02 -2.92207636e-02  1.49325253e-02
   3.85948345e-02  8.18090513e-02  4.24266681e-02  4.69828099e-02]]
Embeddings and documents tuple: ([Document(metadata={'page': 0, 'type': 'image', 'image_id': 'page_0_img_0'}, page_content='[Image: page_0_img_0]')], array([[ 5.28201498e-02, -2.89469007e-02,  1.74309891e-02,
         1.63369700e-02, -1.54654654e-02, -6.71127513e-02,
         5.69875631e-03,  2.18463317e-02,  1.79283340e-02,
        -7.02593150e-03,  3.55944559e-02, -2.55849771e-02,
        -6.82959184e-02, -2.21476089e-02,  7.15988129e-02,
        -1.72400270e-02,  1.57150887e-02,  3.98888849e-02,
         3.23393233e-02,  1.73584279e-02,  2.27170661e-02,
         1.59402117e-02,  7.85336122e-02,  7.15073291e-03,
        -2.01934334e-02, -5.54872863e-03, -5.19220307e-02,
        -4.58653718e-02,  2.47849543e-02, -5.68413809e-02,
        -3.35447043e-02,  3.35388407e-02, -7.93424174e-02,
        -2.17708778e-02,  6.61627054e-02,  1.16499867e-02,
         9.84100252e-03, -1.25356400e-02,  4.77251634e-02,
         6.43127859e-02, -3.35624777e-02, -5.01667820e-02,
        -1.99911613e-02,  8.53948109e-03, -3.21982130e-02,
         3.85400956e-03,  1.26791745e-02, -3.87840122e-02,
         1.57577060e-02,  1.03086233e-02,  7.09600300e-02,
         2.85867453e-02,  1.84890628e-02, -3.91344018e-02,
        -6.58679847e-03, -2.98975892e-02, -6.30583800e-03,
        -3.08233639e-03, -4.15499471e-02,  8.25328752e-02,
        -9.40152034e-02,  7.15690702e-02,  3.45268697e-02,
        -1.24099422e-02, -1.18261939e-02,  5.18359654e-02,
        -6.12958744e-02, -1.36278495e-02, -6.66862680e-03,
         1.33217480e-02, -4.58172075e-02, -5.58411516e-03,
        -8.18797201e-02,  2.74488959e-03,  4.53055762e-02,
        -3.91195118e-02, -3.11953928e-02, -5.42178601e-02,
        -8.13572761e-03, -8.19108188e-02, -2.06156410e-02,
         2.18037572e-02,  3.48309688e-02,  5.01682311e-02,
         2.56847218e-02, -6.77724369e-03,  6.64551780e-02,
        -2.05687038e-03, -2.83202399e-02,  3.82270813e-02,
         3.65018360e-02,  3.45934592e-02, -3.84459108e-01,
        -2.16600336e-02, -4.41802330e-02,  2.25678459e-02,
         5.02284877e-02,  3.68983075e-02, -2.63384241e-03,
         1.93641372e-02, -2.63152248e-03,  3.89683107e-03,
         1.93143878e-02, -1.03901299e-02,  5.18069118e-02,
         2.05651261e-02, -1.27199396e-01, -2.25554109e-02,
        -4.38304506e-02,  5.85544556e-02,  1.54178916e-03,
        -6.75620511e-03, -2.08066907e-02, -2.17927210e-02,
         5.40724285e-02, -1.89968590e-02, -8.62799678e-03,
         1.71082150e-02,  7.55818374e-03, -6.68797195e-02,
        -2.99453009e-02,  4.93779080e-04, -2.97034588e-02,
        -2.65041292e-02,  3.10650039e-02,  9.16308630e-03,
        -1.97514109e-02,  2.10116841e-02, -5.96522428e-02,
        -3.52309719e-02,  8.51649120e-02, -2.30177399e-03,
        -6.40738988e-03,  7.21026585e-02,  8.26565549e-03,
        -3.20794769e-02,  3.35899815e-02,  7.87282269e-03,
        -2.63684010e-03, -1.17886076e-02, -3.17658111e-02,
        -8.18534121e-02,  1.66009944e-02,  3.93467918e-02,
        -1.70604475e-02,  3.29444483e-02, -1.56130642e-02,
         7.39060482e-03, -6.34471253e-02,  3.40187475e-02,
        -1.48546565e-02, -7.47628063e-02,  5.24979122e-02,
        -4.86914963e-02, -9.18505434e-03, -3.86270098e-02,
        -4.36285511e-02,  5.96775068e-03,  2.60059647e-02,
         3.10429279e-02, -2.48727202e-02, -1.43901808e-02,
        -1.87258236e-02, -5.10622486e-02, -4.60099149e-03,
        -5.19391783e-02, -5.86062036e-02,  3.46517041e-02,
         3.32881473e-02,  1.43726706e-03, -3.07245087e-02,
        -2.08591092e-02, -2.00603269e-02,  3.88395824e-02,
        -1.17996382e-02, -4.09208275e-02, -8.54374766e-02,
         1.62891895e-02,  4.93702479e-02,  6.83252737e-02,
         3.13974321e-02, -3.62515599e-02, -2.52614077e-02,
        -3.60778086e-02,  1.69477016e-02, -1.82619467e-02,
         5.39210513e-02, -1.18768532e-02,  2.71627158e-02,
        -9.53129772e-03,  2.23751608e-02,  2.41800603e-02,
         1.79639589e-02, -1.04727065e-02, -6.61592856e-02,
        -1.73896663e-02,  2.58037504e-02,  5.98170273e-02,
         5.44711482e-03, -2.70170290e-02,  1.29560120e-02,
        -3.52155305e-02,  5.38866110e-02, -1.95626412e-02,
        -1.82315893e-02,  5.48112281e-02,  1.54143209e-02,
         2.17825491e-02, -3.89961489e-02,  5.15924580e-02,
         1.36556905e-02, -5.47495857e-02,  4.33800220e-02,
         3.39341946e-02, -2.39490718e-02, -1.99036673e-04,
         5.18728383e-02, -5.61167544e-04, -1.98345296e-02,
        -2.97282152e-02,  1.36050522e-01, -2.71355044e-02,
         2.85370369e-03, -6.85995072e-03, -4.26667295e-02,
        -3.98030654e-02,  3.02599259e-02,  3.19269137e-03,
         2.38083093e-03,  3.71215865e-02,  4.13184194e-03,
        -5.73790595e-02, -1.04904510e-02, -2.13773940e-02,
        -6.38544187e-02, -2.30079964e-02,  3.22966911e-02,
         6.07895548e-04, -2.32409569e-03,  3.30480374e-02,
        -1.00956475e-02,  3.14206965e-02,  6.41541323e-03,
        -4.05689217e-02, -5.20430505e-02,  7.12989867e-02,
        -4.03703004e-02, -1.03572465e-01,  4.12928909e-02,
        -1.64480340e-02, -1.41749009e-02,  7.71520892e-03,
         1.62819270e-02, -4.56863735e-03, -2.21158043e-02,
        -4.89742262e-03, -2.03384329e-02,  5.46296909e-02,
        -2.03231461e-02,  1.19995733e-03,  3.01321466e-02,
        -4.77520749e-02, -4.96925972e-02,  4.25957963e-02,
         6.85990229e-02, -1.54449241e-02, -5.15765436e-02,
        -6.81070611e-03, -3.63682434e-02, -2.80517396e-02,
        -3.31809116e-03,  5.54060675e-02, -1.82694700e-02,
        -2.78153308e-02, -6.19434118e-02, -1.00432634e-02,
         2.42223181e-02,  4.56081191e-03,  2.54165055e-03,
        -4.05381061e-02,  1.35574527e-02, -6.80027297e-03,
        -1.66313965e-02,  2.07290016e-02,  4.41852584e-02,
        -1.82192903e-02, -3.12922820e-02,  1.56076560e-02,
        -5.51178567e-02, -1.12846624e-02, -2.22994741e-02,
        -3.42523791e-02, -7.47880060e-03,  9.82279330e-03,
         1.77619141e-02,  9.06216800e-02, -4.48196046e-02,
         2.63618156e-02,  2.12457217e-02, -1.69148352e-02,
         4.90086712e-02,  1.70034953e-04, -4.55072187e-02,
        -1.54487547e-02, -1.61751788e-02,  2.88299024e-02,
        -6.62209466e-02,  5.37483487e-03,  4.65898104e-02,
         8.03779997e-03, -3.44116837e-02, -2.64642332e-02,
         7.20853284e-02,  8.79337117e-02, -1.40830018e-02,
        -3.69650237e-02, -4.79657948e-03,  2.95678247e-02,
         4.12016101e-02,  5.55572137e-02,  2.68792249e-02,
        -1.76961180e-02, -9.87742096e-02, -5.99063672e-02,
        -8.69186968e-03,  2.87706628e-02, -9.04477853e-03,
        -5.45898527e-02, -1.23412057e-03, -7.74095058e-02,
        -4.36008051e-02,  2.42092963e-02, -7.75668863e-03,
        -7.23434612e-03,  6.69272151e-03,  5.48007861e-02,
         7.58609995e-02, -2.66691577e-02,  1.22452462e-02,
        -6.08764924e-02,  4.58063930e-02, -2.45587267e-02,
         5.05850688e-02,  3.61491600e-03,  3.64177264e-02,
        -2.18903944e-02,  3.42300497e-02, -8.78402905e-04,
        -1.34421568e-02, -1.42149301e-02,  4.02767211e-02,
         2.91493032e-02,  2.07964871e-02, -1.57252122e-02,
         1.64680555e-02, -1.75739266e-02, -8.92859325e-03,
        -2.22381074e-02, -1.26677342e-02,  4.12622839e-02,
         2.21746974e-02, -5.73270209e-02, -3.79629731e-02,
         1.37213804e-02, -1.20482810e-01,  5.83990104e-02,
         4.89621870e-02,  1.11619554e-01,  4.21396792e-02,
         3.16086672e-02, -2.63955258e-02,  1.18415337e-02,
         1.79890729e-02,  2.74993442e-02,  2.10113544e-02,
         1.44099984e-02, -6.04886152e-02, -6.11626543e-03,
        -4.68411706e-02, -7.14524090e-03,  5.94036793e-03,
         3.22863609e-02,  4.80204448e-03,  4.34580371e-02,
        -5.02960756e-02,  5.37607595e-02,  3.29028592e-02,
         3.56315542e-03, -6.46850392e-02, -6.53889403e-02,
         4.81694788e-02,  8.92973412e-03,  5.13658335e-04,
        -4.13768552e-02,  1.47550013e-02, -3.80635746e-02,
        -6.30386267e-03, -4.05390840e-03,  2.54407451e-02,
         6.68738484e-02,  3.61541696e-02,  5.69624305e-02,
         2.63534747e-02, -3.40759717e-02, -2.82573197e-02,
         1.47828991e-02, -4.33198102e-02, -4.03080061e-02,
         1.35783935e-02,  3.52248885e-02, -7.61526749e-02,
        -2.71114092e-02, -1.90547202e-02, -3.40878032e-02,
         2.07218472e-02,  2.72022709e-02, -4.38680872e-02,
        -2.84124389e-02,  2.70861499e-02, -8.50250125e-02,
        -2.02701315e-02, -4.66954857e-02, -1.81297921e-02,
        -5.59266172e-02,  7.24113593e-03, -3.68223377e-02,
         9.29199811e-03, -7.15780929e-02, -3.07983339e-01,
        -3.81488428e-02,  1.76629017e-03,  2.89315637e-02,
        -1.90793127e-02, -1.50890006e-02, -1.73174888e-02,
         1.43761719e-02,  3.52066271e-02,  6.78545143e-03,
        -4.04624157e-02, -1.71339582e-03,  1.23046135e-04,
         1.96666084e-02, -1.46515863e-02, -2.93075629e-02,
        -9.43263695e-02,  2.94374786e-02,  2.36306153e-02,
        -5.40001281e-02, -8.28384981e-03, -4.14312072e-02,
         9.22792777e-03, -1.72731671e-02,  3.08061410e-02,
        -7.33285118e-03, -2.84050610e-02,  2.54736803e-02,
        -4.13101278e-02, -2.90292618e-03, -2.06070370e-03,
         1.97196752e-02,  1.17007038e-03,  2.49935426e-02,
        -9.43335220e-02, -2.05900092e-02,  2.66060289e-02,
        -2.26108544e-02, -4.76262309e-02, -3.30112502e-02,
         1.61034130e-02,  4.56044637e-02,  5.99392578e-02,
         4.14500106e-03,  4.74208780e-03, -5.25180623e-02,
        -6.78475294e-03, -6.99203461e-02,  1.72384158e-02,
         1.21974405e-02,  1.76019445e-02, -7.11874664e-03,
        -2.68032234e-02, -5.39622828e-03, -3.98691595e-02,
         7.16916844e-02,  2.07692068e-02, -9.65477992e-03,
        -9.24929380e-02, -1.63771994e-02, -6.25788942e-02,
        -3.25989835e-02,  3.73859592e-02, -5.15659514e-04,
         7.36019015e-02, -5.05403541e-02, -8.50477489e-04,
         2.09879149e-02, -4.97273840e-02,  4.19877209e-02,
        -1.36123383e-02, -2.42299978e-02,  1.32973157e-02,
        -4.47150599e-03, -1.65118407e-02,  2.52476092e-02,
        -3.67144495e-02, -2.17635185e-02, -2.92207636e-02,
         1.49325253e-02,  3.85948345e-02,  8.18090513e-02,
         4.24266681e-02,  4.69828099e-02]], dtype=float32))
`embedding_function` is expected to be an Embeddings object, support for passing in a function will soon be removed.
Vector store: <langchain_community.vectorstores.faiss.FAISS object at 0x000001D27F79BE00>
LLM initialized: client=<openai.resources.chat.completions.completions.Completions object at 0x000001D2ED2DC440> async_client=<openai.resources.chat.completions.completions.AsyncCompletions object at 0x000001D2ED2DCEC0> root_client=<openai.OpenAI object at 0x000001D283E25A90> root_async_client=<openai.AsyncOpenAI object at 0x000001D2ED2DCC20> model_name='gpt-4.1' model_kwargs={} openai_api_key=SecretStr('**********')

Query: What does the chart on page 2 show about revenue trends?
--------------------------------------------------

Retrieved 1 documents:
  - Image from page 0


Answer: The chart on page 2 shows a clear upward trend in revenue over the fiscal year. Each month, the revenue increases steadily, starting at $137,294 in July and rising consistently to $628,242 in June. This indicates strong and continuous revenue growth throughout the year, which aligns with the overall reported growth of +18.54% above the revenue target. The visual trend illustrates positive business performance and successful achievement of financial goals.
======================================================================

Query: Summarize the main findings from the document
--------------------------------------------------

Retrieved 1 documents:
  - Image from page 0


Answer: **Main Findings from the Document:**

1. **Revenue:**
   - **Target:** $3,672,140
   - **Achieved:** $4,353,110
   - **Growth:** +18.54% (above target)

2. **Gross Margin:**
   - **Target:** $1,673,553
   - **Achieved:** $2,099,787
   - **Growth:** +25.47% (above target)

3. **EBITDA:**
   - **Target:** $956,141
   - **Achieved:** $1,507,600
   - **Growth:** +36.78% (above target)

4. **Monthly Revenue Trend:**
   - The revenue increased steadily each month, reaching its highest in June at $628,242.
   - The total revenue for FY25 was $4.35 million.

**Summary:**
All key financial metrics (Revenue, Gross Margin, EBITDA) significantly exceeded their respective targets, showing strong performance growth throughout FY25.
======================================================================

Query: What visual elements are present in the document?
--------------------------------------------------

Retrieved 1 documents:
  - Image from page 0


Answer: The document contains the following visual elements:

1. **Icon**: At the top left, there is an icon of a rising bar chart with an arrow, representing growth or performance.

2. **Bold Header Text**: "FY’25 Performance Highlights" in large, prominent font.

3. **Summary Boxes**: Three boxes summarizing key metrics:
   - **Revenue**: Shows target, achieved value, and growth percentage (in green).
   - **Gross Margin**: Shows target, achieved value, and growth percentage (in green).
   - **EBITDA**: Shows target, achieved value, and growth percentage (in green).

4. **Bar Chart**:
   - Labeled "FY25 Revenue – $4.35M".
   - Displays revenue by month with blue bars.
   - Y-axis shows dollar amounts from $0 to $700,000.
   - X-axis lists the months (Jul, Aug, Sep, Oct, Nov, Apr, May, Jun).
   - Data labels on each bar showing the monthly revenue figure.

5. **Color Usage**:
   - Blue is used for headings and data values.
   - Green is used for growth percentages.
   - Red/pink is used for the main header.

These visual elements work together to present financial performance highlights in a clear and visually engaging way.
======================================================================

(.venv) C:\Continuous Learning\LangchainAndLangraph-KrishNaik>