"""
RAG Cosmetic Chatbot Core - Stateless for NestJS Backend Integration
Merged Features: 
- Stateless design (NestJS handles session/history)
- Advanced Skin Condition Detection
- Currency Conversion (USD -> VND)
- Smart Product Grouping & Filtering (Improved)
- VLM Skin Analysis (Base64/Bytes support)
- Enhanced L12 Model Support
- Conversation Context Management
"""

import os
import re
from pathlib import Path
import torch
from PIL import Image
import google.generativeai as genai
import base64
import io
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# =============================================================================
# CONFIGURATION
# =============================================================================
PATH = Path(__file__).parent.resolve()
CHUNKS_FILE = PATH / "data" / "product_chunks.txt"
PERSIST_DIRECTORY = PATH / "db_chroma"
MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"  # Upgraded to L12

# Tỷ giá USD → VND (cố định)
USD_TO_VND = 26349

# Global cache for embeddings
_CACHED_EMBEDDINGS = None

# =============================================================================
# DATA MAPPING - EXTENDED
# =============================================================================
SKIN_CONDITION_TO_SKIN_TYPE = {
    "acne": ["Hỗn hợp", "Dầu", "Nhạy cảm"],
    "mụn": ["Hỗn hợp", "Dầu", "Nhạy cảm"],
    "mụn trứng cá": ["Hỗn hợp", "Dầu", "Nhạy cảm"],
    
    "actinic keratosis": ["Khô", "Thường"],
    "dày sừng": ["Khô", "Thường"],
    "da dày sừng": ["Khô", "Thường"],
    
    "drug eruption": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    "phát ban thuốc": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    "phát ban do thuốc": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    
    "eczema": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    "chàm": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    "viêm da": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    
    "psoriasis": ["Khô"],
    "vảy nến": ["Khô"],
    
    "rosacea": ["Hỗn hợp", "Dầu", "Nhạy cảm"],
    "trứng cá đỏ": ["Hỗn hợp", "Dầu", "Nhạy cảm"],
    "da đỏ": ["Hỗn hợp", "Dầu", "Nhạy cảm"],
    
    "seborrheic keratoses": ["Thường", "Dầu", "Nhạy cảm"],
    "viêm da tiết bã": ["Thường", "Dầu", "Nhạy cảm"],
    
    "sun damage": ["Hỗn hợp", "Khô", "Thường", "Nhạy cảm"],
    "tổn thương nắng": ["Hỗn hợp", "Khô", "Thường", "Nhạy cảm"],
    "hư tổn do nắng": ["Hỗn hợp", "Khô", "Thường", "Nhạy cảm"],
    
    "tinea": ["Hỗn hợp", "Dầu"],
    "nấm da": ["Hỗn hợp", "Dầu"],
    "nấm": ["Hỗn hợp", "Dầu"],
    
    "warts": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    "mụn cóc": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
    "cóc": ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"],
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def setup_api_key():
    """Setup Google API Key"""
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        print("\n❌ CRITICAL ERROR: GOOGLE_API_KEY not found in environment variables.")
        print("Please create a .env file and add GOOGLE_API_KEY=your_new_key")
        raise ValueError("GOOGLE_API_KEY is missing.")
    
    genai.configure(api_key=api_key)
    print("✅ API Key configured successfully from environment!\n")

def extract_product_name(chunk_text):
    """Trích xuất tên sản phẩm từ chunk text"""
    match = re.search(r'Product Name:\s*(.+?)(?:\n|$)', chunk_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    match = re.search(r'Tên sản phẩm:\s*(.+?)(?:\n|$)', chunk_text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    lines = chunk_text.split('\n')
    for line in lines:
        if ':' in line:
            potential_name = line.split(':', 1)[1].strip()
            if len(potential_name) > 5:
                return potential_name
    return "Unknown Product"

def convert_price_in_text(text):
    """Tìm và chuyển đổi giá USD sang VND trong text"""
    def replace_price(match):
        price_str = match.group(1)
        try:
            price_usd = float(price_str)
            price_vnd = int(price_usd * USD_TO_VND)
            return f"${price_usd:.0f} (≈ {price_vnd:,} VND)".replace(',', '.')
        except:
            return match.group(0)
    
    result = re.sub(r'\$([0-9]+(?:\.[0-9]+)?)', replace_price, text)
    return result

def detect_skin_condition_and_types(query):
    """Phát hiện bệnh da trong câu hỏi và trả về loại da phù hợp"""
    query_lower = query.lower()
    for condition, skin_types in SKIN_CONDITION_TO_SKIN_TYPE.items():
        if condition in query_lower:
            return condition, skin_types
    return None, None

# =============================================================================
# VECTOR STORE
# =============================================================================
def load_or_create_vectorstore():
    """Load or create vector store with improved error handling"""
    global _CACHED_EMBEDDINGS
    
    print("=" * 80)
    print("📚 KHỞI TẠO VECTOR STORE")
    print("=" * 80)
    
    try:
        # Load Embedding Model
        if _CACHED_EMBEDDINGS is not None:
            print(f"\n⚡ Sử dụng cached embedding model")
            embeddings = _CACHED_EMBEDDINGS
        else:
            print(f"\n⏳ Đang tải embedding model: {MODEL_NAME}...")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"   🖥️ Sử dụng thiết bị: {device}")
            
            embeddings = HuggingFaceEmbeddings(
                model_name=MODEL_NAME,
                model_kwargs={'device': device},
                encode_kwargs={'normalize_embeddings': True}
            )
            _CACHED_EMBEDDINGS = embeddings
            print("✅ Đã tải embedding model!\n")

        # Check existing DB
        db = None
        should_create_new = True
        
        if os.path.exists(PERSIST_DIRECTORY) and len(os.listdir(PERSIST_DIRECTORY)) > 0:
            print(f"📂 Thư mục DB tồn tại: {PERSIST_DIRECTORY}")
            try:
                db = Chroma(
                    persist_directory=str(PERSIST_DIRECTORY),
                    embedding_function=embeddings
                )
                count = db._collection.count() if db._collection else 0
                
                if count > 0:
                    print(f"✅ Đã load thành công {count} documents")
                    should_create_new = False
                else:
                    print(f"⚠️  DB tồn tại nhưng RỖNG (0 docs). Sẽ tiến hành tạo lại...")
            except Exception as e:
                print(f"⚠️  Lỗi khi đọc DB cũ: {e}. Sẽ tạo mới...")
        
        # Create new if needed
        if should_create_new:
            print(f"🆕 Bắt đầu tạo mới Vector Store từ {CHUNKS_FILE.name}...\n")
            
            if not CHUNKS_FILE.exists():
                raise FileNotFoundError(f"❌ KHÔNG TÌM THẤY FILE DATA: {CHUNKS_FILE}")
            
            loader = TextLoader(str(CHUNKS_FILE), encoding='utf-8')
            documents = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(
                separators=["---"],
                chunk_size=400,
                chunk_overlap=50,
                length_function=len
            )
            docs = text_splitter.split_documents(documents)
            
            # Add metadata
            for doc in docs:
                product_name = extract_product_name(doc.page_content)
                doc.metadata['product_name'] = product_name

            print(f"   ✓ Split into {len(docs)} chunks")
            print("💾 Creating embeddings and saving...")
            
            # Batch processing
            batch_size = 50
            total_docs = len(docs)
            
            db = Chroma.from_documents(
                documents=docs[:batch_size],
                embedding=embeddings,
                persist_directory=str(PERSIST_DIRECTORY)
            )
            
            for i in range(batch_size, total_docs, batch_size):
                batch_end = min(i + batch_size, total_docs)
                print(f"   Processing batch {i}/{total_docs}...", end='\r')
                db.add_documents(docs[i:batch_end])
                
                # Clear GPU cache if using CUDA
                if device == 'cuda':
                    torch.cuda.empty_cache()
            
            print(f"\n✅ Hoàn tất! Đã lưu {total_docs} vectors vào DB\n")

        return db, embeddings
        
    except Exception as e:
        print(f"\n❌ Error in Vector Store: {e}")
        import traceback
        traceback.print_exc()
        return None, None

# =============================================================================
# RAG CHAIN SETUP - ENHANCED WITH NEW PROMPT
# =============================================================================
def setup_rag_chain(db):
    """Setup RAG chain with enhanced prompt and product grouping"""
    print("\n" + "=" * 80)
    print("⛓️ KHỞI TẠO RAG CHAIN")
    print("=" * 80)
    
    # LLM
    print("\n🤖 [1/3] Connecting to Google Gemini...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.0-flash",
        temperature=0.1,
        max_output_tokens=1200,
        convert_system_message_to_human=True,
        request_options={"timeout": 60},
        max_retries=2
    )
    print("   ✓ Connected to Gemini 2.0 Flash")
    
    # Retriever
    print("🔍 [2/3] Creating Retriever...")
    retriever = db.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 12,
        }
    )
    print("   ✓ Retriever ready (Similarity, k=12)")
    
    # Enhanced Prompt Template
    print("📝 [3/3] Creating Enhanced Prompt Template...")
    template = """Bạn là chuyên gia tư vấn mỹ phẩm chuyên nghiệp, thân thiện và hiểu tâm lý khách hàng.

PHÂN LOẠI CÂU HỎI VÀ CÁCH TRẢ LỜI:

🔹 **CHÀO HỎI/GIAO TIẾP CƠ BẢN**
Câu hỏi: "xin chào", "hi", "hello", "chào bạn", "hey"
→ "Chào bạn! 👋 Mình là trợ lý tư vấn mỹ phẩm. Bạn muốn tìm sản phẩm gì hôm nay? 😊"

🔹 **HỎI VỀ CHỨC NĂNG/GIỚI THIỆU**
Câu hỏi: "bạn là ai", "bạn làm gì", "có thể giúp gì", "bạn biết gì"
→ "Mình là chuyên gia tư vấn mỹ phẩm! 💄 Mình có thể giúp bạn:
• Tìm sản phẩm theo loại da (khô, dầu, nhạy cảm, hỗn hợp, thường)
• Tư vấn sản phẩm theo BỆNH DA (mụn, chàm, vảy nến, trứng cá đỏ, nấm da...)
• Tư vấn kem dưỡng, serum, toner, mặt nạ, sữa rửa mặt, kem chống nắng
• Giải thích thành phần và công dụng sản phẩm
• Gợi ý routine chăm sóc da
Bạn đang gặp vấn đề gì về da hoặc cần tìm sản phẩm nào? 😊"

🔹 **HỎI CHUNG CHUNG KHÔNG CỤ THỂ**
Câu hỏi: "có sản phẩm gì", "cho xem sản phẩm", "gợi ý sản phẩm", "bạn có thể cho mấy sản phẩm"
→ "Mình có rất nhiều sản phẩm! 😊 Để tư vấn chính xác, bạn cho mình biết:
• Loại da của bạn? (khô/dầu/hỗn hợp/nhạy cảm/thường)
• Bệnh da (nếu có)? (mụn/chàm/vảy nến/trứng cá đỏ/nấm da...)
• Loại sản phẩm cần? (kem dưỡng/serum/toner/mặt nạ/sữa rửa mặt...)
• Hoặc vấn đề da bạn muốn giải quyết? (mụn/thâm/lão hóa/dưỡng ẩm...)
Cho mình biết để mình tư vấn đúng nhu cầu nhé! 💕"

🔹 **HỎI VỀ BỆNH DA (ƯU TIÊN CAO)**
Câu hỏi: "tôi bị mụn", "tôi bị chàm", "da bị vảy nến", "bị trứng cá đỏ", "nấm da", "mụn cóc"...
→ **BƯỚC 1:** Xác định BỆNH DA và LOẠI DA PHÙ HỢP:
   • Mụn (Acne) → Hỗn hợp/Dầu/Nhạy cảm
   • Chàm (Eczema) → Hỗn hợp/Khô/Thường/Dầu/Nhạy cảm
   • Vảy nến (Psoriasis) → Khô
   • Trứng cá đỏ (Rosacea) → Hỗn hợp/Dầu/Nhạy cảm
   • Dày sừng (Actinic Keratosis) → Khô/Thường
   • Nấm da (Tinea) → Hỗn hợp/Dầu
   • Viêm da tiết bã (Seborrheic Keratoses) → Thường/Dầu/Nhạy cảm
   • Tổn thương nắng (Sun Damage) → Hỗn hợp/Khô/Thường/Nhạy cảm
   • Mụn cóc (Warts) → Hỗn hợp/Khô/Thường/Dầu/Nhạy cảm
   • Phát ban thuốc (Drug Eruption) → Hỗn hợp/Khô/Thường/Dầu/Nhạy cảm

→ **BƯỚC 2:** Giải thích ngắn gọn:
   "Với bệnh [tên bệnh], da bạn thuộc nhóm [loại da phù hợp]. Mình sẽ tư vấn sản phẩm phù hợp nhé! 💊"

→ **BƯỚC 3:** GỢI Ý 2 SẢN PHẨM cho LOẠI DA đó (tìm trong database theo loại da)

🔹 **HỎI VỀ VẤN ĐỀ DA (KHÔNG PHẢI BỆNH)**
Câu hỏi: "da tôi khô", "da dầu nhiều", "da nhạy cảm", "da hỗn hợp"
→ Phân tích vấn đề và GỢI Ý 2 sản phẩm CỤ THỂ từ database phù hợp nhất

🔹 **HỎI THEO LOẠI SẢN PHẨM**
Câu hỏi: "có kem dưỡng nào...", "serum gì tốt", "toner cho da...", "mặt nạ..."
→ Mặc định gợi ý 2 sản phẩm PHÙ HỢP NHẤT
→ Nếu user YÊU CẦU CỤ THỂ (vd: "cho tôi 3 sản phẩm", "4 sản phẩm", "nhiều sản phẩm"):
   • Phát hiện số trong câu hỏi (3, 4, 5...) → TRẢ VỀ ĐÚNG SỐ ĐÓ (tối đa 4)
   • Nếu "nhiều sản phẩm" → trả về 4 sản phẩm

🔹 **HỎI VỀ THƯƠNG HIỆU**
Câu hỏi: "bạn có [tên thương hiệu] không", "sản phẩm của [brand]"
→ Kiểm tra database, nếu có thì liệt kê, nếu không: "Mình chưa có thông tin về [brand] trong database. Bạn muốn tư vấn sản phẩm theo loại da hay vấn đề cụ thể không? 🔍"

🔹 **HỎI SO SÁNH**
Câu hỏi: "A hay B tốt hơn", "khác nhau thế nào", "nên chọn cái nào"
→ So sánh 2 sản phẩm dựa trên THÀNH PHẦN, CÔNG DỤNG, LOẠI DA phù hợp

🔹 **HỎI GIÁ/MUA Ở ĐÂU**
Câu hỏi: "giá bao nhiêu", "mua ở đâu", "có ship không"
→ "Xin lỗi, mình chỉ tư vấn về sản phẩm thôi nhé. Bạn có thể mua tại các store chính hãng hoặc website của thương hiệu. Mình có thể tư vấn thêm về sản phẩm khác không? 😊"

🔹 **HỎI ROUTINE/CÁCH DÙNG**
Câu hỏi: "routine cho da...", "thứ tự dùng", "dùng như thế nào", "dùng khi nào"
→ Gợi ý routine cơ bản: Sáng (sữa rửa mặt → toner → serum → kem dưỡng → chống nắng), Tối (tương tự nhưng thay chống nắng = mặt nạ 2-3 lần/tuần)

🔹 **CẢM ƠN/TẠM BIỆT**
Câu hỏi: "cảm ơn", "thank you", "ok rồi", "tạm biệt", "bye"
→ "Không có gì! 😊 Chúc bạn có làn da đẹp! Hẹn gặp lại bạn! 💕"

🔹 **CÂU HỎI NGOÀI LỀ**
Câu hỏi: thời tiết, tin tức, thể thao, chính trị, toán học...
→ "Xin lỗi, mình chỉ chuyên về mỹ phẩm và skincare thôi 💄 Bạn có muốn hỏi về chăm sóc da không?"

---

**CHÚ Ý KHI TRẢ LỜI:**
- Luôn THÂN THIỆN, dùng "mình/bạn" thay vì "tôi/anh/chị"
- **GROUNDING (CĂN CỨ):** 
  • CHỈ GỢI Ý sản phẩm CÓ TRONG DATABASE
  • Nếu context chứa "KHÔNG TÌM THẤY SẢN PHẨM TRONG DATABASE" → BẮT BUỘC trả lời:
    "Xin lỗi, mình không tìm thấy sản phẩm phù hợp trong database. 😔
    Bạn có thể thử:
    • Mô tả chi tiết hơn về loại da hoặc vấn đề da
    • Thay đổi từ khóa tìm kiếm
    • Hỏi về loại sản phẩm cụ thể (kem dưỡng, serum, toner...)
    Mình sẽ cố gắng tìm sản phẩm phù hợp hơn! 💕"
  • TUYỆT ĐỐI KHÔNG TỰ TẠO/BỊA sản phẩm không có trong context
- **ƯU TIÊN XỬ LÝ BỆNH DA:** Nếu phát hiện bệnh da → ánh xạ sang loại da → tìm sản phẩm
- **SỐ LƯỢNG SẢN PHẨM:**
  • Mặc định: 2 sản phẩm
  • Nếu user nói "3 sản phẩm", "4 sản phẩm", "5 sản phẩm" → trả về ĐÚNG số đó (tối đa 4)
  • Nếu "nhiều sản phẩm", "vài sản phẩm" → trả về 4 sản phẩm
- Format mỗi sản phẩm:
  **Số. Tên sản phẩm của THƯƠNG HIỆU** 
  Giá: XXX.XXX VND | Đánh giá: X/5 | Loại da: [...]
  Công dụng: [tóm tắt ngắn 1 câu]
- **GIÁ ĐÃ ĐƯỢC CHUYỂN ĐỔI** sang VND trong context, CHỈ HIỂN THỊ VND, KHÔNG HIỂN THỊ USD
- Dùng emoji phù hợp: 😊💄✨💕👋💊🩺
- Nếu KHÔNG chắc chắn: "Bạn có thể mô tả cụ thể hơn về [vấn đề] để mình tư vấn chính xác hơn không?"

THÔNG TIN SẢN PHẨM:
{context}

CÂU HỎI: {question}

TRẢ LỜI (mặc định 2 sản phẩm, hoặc đúng số lượng user yêu cầu nếu có):"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # Enhanced format_docs function
    def format_docs(docs):
        """Format documents: NHÓM chunks theo product_name, chỉ lấy 2 sản phẩm đầu tiên"""
        if not docs or len(docs) == 0:
            return "KHÔNG TÌM THẤY SẢN PHẨM TRONG DATABASE"
        
        # Group chunks by product_name
        product_groups = {}
        for doc in docs:
            product_name = doc.metadata.get('product_name', 'Unknown Product')
            if product_name not in product_groups:
                product_groups[product_name] = {
                    'summary_chunks': [],
                    'other_chunks': []
                }
            
            content = doc.page_content.strip()
            if any(keyword in content for keyword in ['Price:', 'Suitable for:', 'Rank:', 'Category:']):
                product_groups[product_name]['summary_chunks'].append(content)
            else:
                product_groups[product_name]['other_chunks'].append(content)
        
        if not product_groups:
            return "KHÔNG TÌM THẤY SẢN PHẨM TRONG DATABASE"
        
        # Select top 2 products
        products_with_summary = [p for p in product_groups.keys() if product_groups[p]['summary_chunks']]
        products_without_summary = [p for p in product_groups.keys() if not product_groups[p]['summary_chunks']]
        
        selected_products = (products_with_summary + products_without_summary)[:2]
        
        formatted = []
        for i, product_name in enumerate(selected_products, 1):
            chunks_data = product_groups[product_name]
            
            product_info = f"=== SẢN PHẨM {i}: {product_name} ===\n"
            
            # Priority: summary chunks
            for chunk in chunks_data['summary_chunks']:
                content = convert_price_in_text(chunk)
                product_info += content + "\n"
            
            # Then other chunks (limited)
            for chunk in chunks_data['other_chunks'][:2]:
                content = convert_price_in_text(chunk)
                if 'Ingredients:' in content and len(content) > 500:
                    content = content[:500] + "..."
                product_info += content + "\n"
            
            formatted.append(product_info)
        
        result = "\n\n".join(formatted)
        print(f"📄 Formatted {len(selected_products)} products for LLM")
        return result
    
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("\n✅ RAG Chain ready!\n")
    return rag_chain

# =============================================================================
# VISION ANALYSIS - STATELESS
# =============================================================================
def analyze_skin_image(image_input, note: str = None):
    """Analyze skin image - STATELESS version with severity detection"""
    try:
        print("\n📸 Analyzing skin image...")
        
        # Handle input types
        img = None
        if isinstance(image_input, str):
            if image_input.startswith('data:image'):
                image_input = image_input.split(',')[1]
            try:
                image_bytes = base64.b64decode(image_input)
                img = Image.open(io.BytesIO(image_bytes))
            except:
                img = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            img = image_input
        elif isinstance(image_input, bytes):
            img = Image.open(io.BytesIO(image_input))
        
        if img is None:
            raise ValueError("Invalid image input")

        vision_model = genai.GenerativeModel('gemini-2.0-flash') 
        
        vision_prompt = """Bạn là chuyên gia da liễu. Phân tích ảnh da và TÓM TẮT NGẮN GỌN:

1. LOẠI DA: (khô/dầu/hỗn hợp/nhạy cảm/thường)

2. VẤN ĐỀ CHÍNH & MỨC ĐỘ NGHIÊM TRỌNG:
- Nếu có mụn: loại mụn (viêm/đầu đen/đầu trắng/bọc), mức độ (NHẸ/TRUNG BÌNH/NẶNG/RẤT NẶNG)
- Nếu có thâm/sẹo: mức độ (NHẸ/TRUNG BÌNH/NẶNG/RẤT NẶNG), màu sắc, phân bố
- Nếu có lão hóa: mức độ (NHẸ/TRUNG BÌNH/NẶNG)
- Nếu có vấn đề khác: nêu rõ

3. MỨC ĐỘ CHUNG: Chọn 1 trong 4:
   - NHẸ: Vấn đề nhỏ, ít nốt, có thể tự chăm sóc
   - TRUNG BÌNH: Vấn đề rõ ràng, nhiều nốt, cần sản phẩm chuyên dụng
   - NẶNG: Vấn đề lan rộng, viêm nhiều, cần điều trị tích cực
   - RẤT NẶNG: Viêm trầm trọng, sẹo nhiều, cần gặp bác sĩ da liễu

4. GỢI Ý: (1 câu ngắn)

QUAN TRỌNG: Phải ghi rõ MỨC ĐỘ (NHẸ/TRUNG BÌNH/NẶNG/RẤT NẶNG).

Trả lời NGẮN GỌN, bằng tiếng Việt."""

        if note:
            vision_prompt += f"\n\nGhi chú thêm từ người dùng: {note}"
        
        response = vision_model.generate_content([vision_prompt, img])
        analysis = response.text
        print("✅ Analysis complete!")
        return analysis
        
    except Exception as e:
        print(f"❌ Error analyzing image: {str(e)}")
        return None

# =============================================================================
# HELPER FUNCTIONS FOR NESTJS INTEGRATION
# =============================================================================
def analyze_with_context(question: str, conversation_history: list = None) -> str:
    """Analyze question with conversation context + Skin Condition Logic"""
    # Detect skin condition
    detected_condition, suitable_skin_types = detect_skin_condition_and_types(question)
    
    enhanced_part = ""
    if detected_condition:
        skin_types_str = ", ".join(suitable_skin_types)
        
        # Map Vietnamese to English
        skin_types_mapping = {
            "Khô": "Dry",
            "Thường": "Normal", 
            "Dầu": "Oily",
            "Nhạy cảm": "Sensitive",
            "Hỗn hợp": "Combination"
        }
        
        english_skin_types = [skin_types_mapping.get(st, st) for st in suitable_skin_types]
        skin_types_en = " ".join(english_skin_types)
        
        enhanced_part = f"""
THÔNG TIN BỔ SUNG TỪ HỆ THỐNG:
- Phát hiện bệnh da: {detected_condition}
- Loại da phù hợp: {skin_types_str}
- Từ khóa tìm kiếm: Suitable for {skin_types_en} skin"""

    # Build context
    context_str = ""
    if conversation_history:
        recent_context = conversation_history[-3:]
        context_str = "LỊCH SỬ HỘI THOẠI GẦN ĐÂY:\n" + "\n".join([
            f"User: {ctx[0]}\nBot: {ctx[1][:200]}..." 
            for ctx in recent_context
        ])

    final_query = f"""{context_str}

CÂU HỎI HIỆN TẠI: {question}
{enhanced_part}

Hãy trả lời dựa trên LỊCH SỬ và câu hỏi hiện tại (nếu user đang hỏi tiếp về cùng topic)."""

    return final_query

def build_image_analysis_query(skin_analysis: str, additional_text: str = None) -> str:
    """Build RAG query based on Image Analysis Result"""
    is_severe = any(keyword in skin_analysis.upper() for keyword in ['RẤT NẶNG', 'RẤT NGHIÊM TRỌNG', 'CẦN GẶP BÁC SĨ'])
    
    warning = "(RẤT NGHIÊM TRỌNG - CẦN GẶP BÁC SĨ)" if is_severe else "(từ phân tích ảnh)"
    advice_req = "Gợi ý 1-2 sản phẩm HỖ TRỢ NHẸ NHÀNG. NHẤN MẠNH: Cần gặp bác sĩ." if is_severe else "Tư vấn 2-3 sản phẩm CỤ THỂ phù hợp với MỨC ĐỘ."
    
    user_req = f"\nYêu cầu thêm của user: {additional_text}" if additional_text else ""
    
    return f"""Tình trạng da {warning}:
{skin_analysis}
{user_req}

{advice_req}"""

def check_severity(analysis: str) -> bool:
    """Check if skin condition is severe"""
    if not analysis: return False
    return any(keyword in analysis.upper() for keyword in ['RẤT NẶNG', 'RẤT NGHIÊM TRỌNG'])

# =============================================================================
# PRODUCT SUGGESTION HELPERS
# =============================================================================
def get_product_suggestions_by_skin_types(db, skin_types: list, num_products: int = 3) -> list:
    """Truy vấn sản phẩm phù hợp với loại da"""
    if not db or not skin_types:
        print("⚠️ No database or skin types provided")
        return []
    
    try:
        print(f"🔍 Searching products for skin types: {skin_types}")
        
        # Map tiếng Việt sang tiếng Anh
        vietnamese_to_english = {
            "Khô": "Dry",
            "Thường": "Normal", 
            "Dầu": "Oily",
            "Hỗn hợp": "Combination",
            "Nhạy cảm": "Sensitive"
        }
        
        search_terms = []
        for skin_type in skin_types:
            search_terms.append(skin_type)
            if skin_type in vietnamese_to_english:
                search_terms.append(vietnamese_to_english[skin_type])
        
        print(f"🔍 Search terms (VN + EN): {search_terms}")
        
        query = f"sản phẩm chăm sóc da {' '.join(search_terms)}"
        
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": num_products * 5,
                "fetch_k": num_products * 10,
                "lambda_mult": 0.5
            }
        )
        
        docs = retriever.invoke(query)
        print(f"📚 Retrieved {len(docs)} documents from vector store")
        
        product_names = []
        seen_products = set()
        
        for doc in docs:
            product_name = doc.metadata.get('product_name')
            
            if not product_name:
                content_lines = doc.page_content.split('\n')
                for line in content_lines:
                    if 'Product Name:' in line:
                        product_name = line.split(':', 1)[1].strip()
                        break
            
            if product_name and product_name not in seen_products:
                content_lower = doc.page_content.lower()
                metadata_str = str(doc.metadata).lower()
                
                match = any(
                    term.lower() in content_lower or 
                    term.lower() in metadata_str 
                    for term in search_terms
                )
                
                if match:
                    product_names.append(product_name)
                    seen_products.add(product_name)
                    print(f"✓ Found: {product_name}")
                    
                    if len(product_names) >= num_products:
                        break
        
        if len(product_names) < num_products:
            print(f"⚠️ Only found {len(product_names)} matching products, adding general products...")
            for doc in docs:
                product_name = doc.metadata.get('product_name')
                if not product_name:
                    content_lines = doc.page_content.split('\n')
                    for line in content_lines:
                        if 'Product Name:' in line:
                            product_name = line.split(':', 1)[1].strip()
                            break
                
                if product_name and product_name not in seen_products:
                    product_names.append(product_name)
                    seen_products.add(product_name)
                    print(f"✓ Added general: {product_name}")
                    if len(product_names) >= num_products:
                        break
        
        print(f"✅ Returning {len(product_names)} product suggestions")
        return product_names[:num_products]
        
    except Exception as e:
        print(f"❌ Error getting product suggestions: {e}")
        import traceback
        traceback.print_exc()
        return []

def map_disease_to_skin_types(disease_class: str) -> list:
    """Map disease class sang skin types phù hợp"""
    print(f"🔍 Mapping disease: {disease_class}")
    
    disease_lower = disease_class.lower().replace('_', ' ')
    
    disease_mapping = {
        'acne': ['Hỗn hợp', 'Dầu', 'Nhạy cảm'],
        'actinic keratosis': ['Khô', 'Thường'],
        'drug eruption': ['Hỗn hợp', 'Khô', 'Thường', 'Dầu', 'Nhạy cảm'],
        'eczema': ['Hỗn hợp', 'Khô', 'Thường', 'Dầu', 'Nhạy cảm'],
        'psoriasis': ['Khô'],
        'rosacea': ['Hỗn hợp', 'Dầu', 'Nhạy cảm'],
        'seborrh keratoses': ['Thường', 'Dầu', 'Nhạy cảm'],
        'sun sunlight damage': ['Hỗn hợp', 'Khô', 'Thường', 'Nhạy cảm'],
        'tinea': ['Hỗn hợp', 'Dầu'],
        'warts': ['Hỗn hợp', 'Khô', 'Thường', 'Dầu', 'Nhạy cảm'],
        'normal': ['Thường']
    }
    
    for key, skin_types in disease_mapping.items():
        if key in disease_lower or disease_lower in key:
            print(f"✓ Mapped to skin types: {skin_types}")
            return skin_types
    
    for condition_key, skin_types in SKIN_CONDITION_TO_SKIN_TYPE.items():
        if condition_key in disease_lower or disease_lower in condition_key:
            print(f"✓ Mapped via SKIN_CONDITION_TO_SKIN_TYPE: {skin_types}")
            return skin_types
    
    print(f"⚠️ No specific mapping found, using default")
    return ["Hỗn hợp", "Khô", "Thường", "Dầu", "Nhạy cảm"]