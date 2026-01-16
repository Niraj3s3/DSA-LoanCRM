from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import requests
import json
import pandas as pd
import logging
import os
import re
import traceback
import threading
import time

logger = logging.getLogger(__name__)

# ==================== BASE DIR & PATHS ====================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "chat", "bank_loans.csv")

# ==================== OLLAMA CONFIG ====================
OLLAMA_API_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_MODEL = "mistral"

# ==================== GLOBAL CACHE ====================
BANKS_DATA = None
CSV_LOCK = threading.Lock()
OLLAMA_AVAILABLE = False  # Track Ollama status

# ==================== CHECK OLLAMA CONNECTION ====================
def check_ollama_connection():
    """Check if Ollama is running and available"""
    global OLLAMA_AVAILABLE
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=3)
        OLLAMA_AVAILABLE = response.status_code == 200
        if OLLAMA_AVAILABLE:
            print("✅ Ollama is connected and running")
        else:
            print("❌ Ollama returned non-200 status")
        return OLLAMA_AVAILABLE
    except requests.exceptions.ConnectionError:
        OLLAMA_AVAILABLE = False
        print("❌ Ollama connection failed - Is 'ollama serve' running?")
        return False
    except Exception as e:
        OLLAMA_AVAILABLE = False
        print(f"❌ Ollama check error: {e}")
        return False

# Check on startup
check_ollama_connection()

def load_csv_data():
    """Load and cache CSV data safely"""
    global BANKS_DATA
    try:
        with CSV_LOCK:
            if os.path.exists(CSV_PATH):
                BANKS_DATA = pd.read_csv(CSV_PATH)
                print(f"✅ CSV Loaded: {len(BANKS_DATA)} records")
                print(f"✅ Columns: {list(BANKS_DATA.columns)}")
            else:
                print(f"⚠️ CSV not found at {CSV_PATH}")
                BANKS_DATA = pd.DataFrame()
    except Exception as e:
        print(f"❌ CSV Error: {e}")
        BANKS_DATA = pd.DataFrame()

load_csv_data()

# ==================== SYSTEM PROMPT ====================
SYSTEM_PROMPT = """You are Secur Bank AI, a helpful banking assistant in India.

CRITICAL RULES:
1. If user writes in MARATHI, respond ONLY in MARATHI
2. If user writes in HINDI, respond ONLY in HINDI  
3. If user writes in ENGLISH, respond ONLY in ENGLISH
4. NEVER mix languages in one response
5. Keep answers short and helpful (2-3 sentences)
6. Be friendly and professional

You can answer:
- What services you offer
- How to apply for loans
- Banking questions
- Loan eligibility
- General banking advice
- Anything else the user asks

Always be helpful and specific about banking services."""

# ==================== LANGUAGE DETECTION ====================
def detect_language(text):
    """Detect language with accuracy"""
    # Check for Devanagari script (Marathi/Hindi)
    has_devanagari = any('\u0900' <= char <= '\u097F' for char in text)
    
    if not has_devanagari:
        return "english"
    
    # Marathi-specific indicators
    marathi_indicators = [
        'मला', 'तुम्हाला', 'आहे', 'हवा', 'हवे', 'आहेत', 'आह',
        'मिळत', 'मिलत', 'घेता', 'कर्ज', 'पगार', 'वेतन', 'काय',
        'कोणता', 'कोणती', 'असेल', 'होईल', 'येईल'
    ]
    
    if any(word in text for word in marathi_indicators):
        return "marathi"
    
    # Default to Hindi if Devanagari detected
    return "hindi"

# ==================== SALARY EXTRACTION ====================
def extract_salary(text):
    """Extract salary amount from text safely"""
    try:
        patterns = [
            (r'(\d{4,6})\s*(?:per\s+month|monthly|महीने|मासिक|हर\s+महीने)', 1),
            (r'(?:earn|earning|salary|पगार|वेतन|कमाई|मिलत|मिलता|मिलती)\s*(?:rs\.?|₹)?\s*(\d+)', 1),
            (r'₹?\s*(\d+)\s*(?:हजार|k|K|लाख|thousand)', 'multiply'),
            (r'(?:हजार|k|K|thousand)\s*(\d+)', 'multiply'),
            (r'(\d+)\s*लाख', lambda x: int(x) * 100000),
            (r'(\d+)\s*lakh', lambda x: int(x) * 100000),
            (r'(\d+)', 1),  # Last resort: any number
        ]
        
        for pattern, action in patterns:
            match = re.search(pattern, text, re.UNICODE | re.IGNORECASE)
            if match:
                if action == 'multiply':
                    salary = int(match.group(1)) * 1000
                elif callable(action):
                    salary = action(match.group(1))
                else:
                    salary = int(match.group(action))
                
                # Validation range (10k to 1 crore)
                if 10000 <= salary <= 10000000:
                    return salary
    except Exception as e:
        print(f"⚠️ Salary extraction error: {e}")
    
    return None

# ==================== LOAN TYPE DETECTION ====================
def detect_loan_type(text):
    """Detect loan type from text"""
    text_lower = text.lower()
    
    # Car Loan
    if any(w in text_lower for w in ['car', 'vehicle', 'auto', 'कार', 'गाडी', 'वाहन', 'ऑटो', 'कारचा', 'कारचे']):
        return "Car"
    
    # Home Loan
    if any(w in text_lower for w in ['home', 'house', 'property', 'घर', 'मकान', 'गृह', 'होम', 'प्रॉपर्टी', 'घरचा', 'घरचे']):
        return "Home"
    
    # Personal Loan
    if any(w in text_lower for w in ['personal', 'व्यक्तिगत', 'निजी', 'पर्सनल', 'व्यक्तिगत कर्ज']):
        return "Personal"
    
    return None

# ==================== LOAN QUERY DETECTION ====================
def is_loan_query(text):
    """Check if message is a loan-related query"""
    text_lower = text.lower()
    
    loan_keywords = [
        'loan', 'emi', 'लोन', 'ईएमआई', 'उधार', 'कर्ज',
        'लोन चाहिए', 'लोन चाहिये', 'लोन हवा', 'लोन हवे',
        'हवा', 'हवे', 'चाहिए', 'चाहिये'
    ]
    
    type_keywords = [
        'car', 'home', 'personal', 'कार', 'घर', 'व्यक्तिगत',
        'गाडी', 'मकान', 'होम', 'निजी'
    ]
    
    has_loan = any(w in text_lower for w in loan_keywords)
    has_type = any(w in text_lower for w in type_keywords)
    
    return has_loan or has_type

# ==================== SAFE CSV COLUMN ACCESS ====================
def get_column_name(df, *possible_names):
    """Safely get column name from possible variations"""
    if df.empty:
        return None
    
    for name in possible_names:
        if name in df.columns:
            return name
    
    return None

# ==================== HANDLE BANK QUERIES ====================
def handle_bank_query(user_message, language):
    """Generate bank recommendations from CSV"""
    try:
        if BANKS_DATA is None or BANKS_DATA.empty:
            return None
        
        salary = extract_salary(user_message)
        loan_type = detect_loan_type(user_message)
        
        print(f"💰 Extracted - Salary: ₹{salary}, Type: {loan_type}")
        
        if not loan_type or not salary:
            return None
        
        # Filter by loan type (with fallback column names)
        loan_type_col = get_column_name(
            BANKS_DATA,
            "Loan_Type", "Loan Type", "LoanType", "loan_type"
        )
        
        if not loan_type_col:
            print("⚠️ No Loan Type column found")
            return None
        
        df = BANKS_DATA[
            BANKS_DATA[loan_type_col].str.lower() == loan_type.lower()
        ].copy()
        
        if df.empty:
            msgs = {
                "marathi": f"<p>⚠️ तुमच्या ₹{salary:,} पगारासाठी {loan_type} लोन सापडले नाहीत.</p>",
                "hindi": f"<p>⚠️ ₹{salary:,} वेतन के लिए {loan_type} लोन उपलब्ध नहीं है।</p>",
                "english": f"<p>⚠️ No {loan_type} loans available for ₹{salary:,} salary.</p>"
            }
            return f'<div class="ai-response">{msgs.get(language, msgs["english"])}</div>'
        
        # Filter by salary eligibility
        salary_col = get_column_name(
            df,
            "Min_Salary", "Min Salary", "MinSalary", "min_salary"
        )
        
        if salary_col:
            # Convert to numeric and filter
            df[salary_col] = pd.to_numeric(df[salary_col], errors='coerce')
            df = df[df[salary_col] <= salary]
        
        if df.empty:
            msgs = {
                "marathi": f"<p>⚠️ आपण या {loan_type} लोनसाठी योग्य नाहीत. अधिक पगार आवश्यक.</p>",
                "hindi": f"<p>⚠️ आप इस {loan_type} लोन के लिए योग्य नहीं हैं।</p>",
                "english": f"<p>⚠️ You don't qualify for {loan_type} loans yet. Need higher salary.</p>"
            }
            return f'<div class="ai-response">{msgs.get(language, msgs["english"])}</div>'
        
        # Sort by interest rate
        rate_col = get_column_name(
            df,
            "Interest_Rate", "Interest Rate (%)", "Interest Rate", "interest_rate"
        )
        
        if rate_col:
            df[rate_col] = pd.to_numeric(df[rate_col], errors='coerce')
            df = df.sort_values(by=rate_col)
        
        best = df.iloc[0]
        
        # Safe column access function
        def safe_val(row, *cols, default="N/A"):
            for col in cols:
                if col in row.index and pd.notna(row[col]):
                    val = row[col]
                    if isinstance(val, (int, float)):
                        if val == int(val):
                            return str(int(val))
                        return str(round(val, 2))
                    return str(val)
            return str(default)
        
        # Extract best option details
        bank_name = safe_val(best, "Bank", "Bank Name", "bank")
        interest_rate = safe_val(best, rate_col or "Interest_Rate")
        tenure = safe_val(best, "Tenure", "tenure")
        max_loan = safe_val(best, "Max_Loan_Amount", "Max Loan Amount", "max_loan")
        
        # Build top banks table
        top_n = min(3, len(df))
        rows = ""
        
        for i in range(top_n):
            bank = df.iloc[i]
            cls = "highlight" if i == 0 else ""
            
            b_name = safe_val(bank, "Bank", "Bank Name", "bank")
            b_rate = safe_val(bank, rate_col or "Interest_Rate")
            b_tenure = safe_val(bank, "Tenure", "tenure")
            b_loan = safe_val(bank, "Max_Loan_Amount", "Max Loan Amount", "max_loan")
            
            rows += f"""<tr class="{cls}">
                <td>{i+1}. {b_name}</td>
                <td class="interest-cell">{b_rate}%</td>
                <td>{b_tenure} yrs</td>
                <td>₹{b_loan.replace('.0', '')}</td>
            </tr>"""
        
        # Build response HTML
        response = f"""<div class="ai-response">
<p><strong>✅ Best {loan_type} Loan for You:</strong></p>
<table class="bank-table">
    <thead><tr>
        <th>Bank</th>
        <th>Rate</th>
        <th>Tenure</th>
        <th>Max Loan</th>
    </tr></thead>
    <tbody>
        <tr class="highlight">
            <td><strong>🏆 {bank_name}</strong></td>
            <td class="interest-cell"><strong>{interest_rate}%</strong></td>
            <td><strong>{tenure} yrs</strong></td>
            <td><strong>₹{max_loan.replace('.0', '')}</strong></td>
        </tr>
    </tbody>
</table>
<p style="margin-top: 12px;"><strong>📊 Other Options:</strong></p>
<table class="bank-table">
    <thead><tr>
        <th>Rank</th>
        <th>Rate</th>
        <th>Tenure</th>
        <th>Max Loan</th>
    </tr></thead>
    <tbody>{rows}</tbody>
</table>
<p style="margin-top: 12px; font-size: 13px;">💡 <strong>{bank_name}</strong> offers {interest_rate}% interest. You qualify for up to ₹{max_loan.replace('.0', '')}!</p>
</div>"""
        
        return response
        
    except Exception as e:
        print(f"❌ Bank query error: {e}")
        traceback.print_exc()
        return None

# ==================== MISTRAL AI RESPONSE ====================
def get_mistral_response(user_message, language):
    """Get Mistral response for general questions"""
    try:
        # Check Ollama connection first
        if not check_ollama_connection():
            print("❌ Ollama not available for Mistral response")
            return None
        
        lang_prompt = {
            "marathi": "उत्तर केवळ मराठीत द्या. इंग्रजी वापरू नका. थोडक्यात उत्तर द्या (2-3 वाक्य).",
            "hindi": "उत्तर केवल हिंदी में दें। अंग्रेजी का उपयोग न करें। संक्षिप्त उत्तर दें (2-3 वाक्य)।",
            "english": "Answer only in English. Do not use other languages. Keep answer short (2-3 sentences)."
        }
        
        full_prompt = f"""{SYSTEM_PROMPT}

{lang_prompt.get(language, lang_prompt['english'])}

Current User Question: {user_message}
Assistant:"""
        
        print(f"🔄 Calling Mistral API for: {user_message[:50]}...")
        
        response = requests.post(
            OLLAMA_API_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": 0.7,
                    "num_predict": 200,
                    "top_k": 40,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1
                }
            },
            timeout=20
        )
        
        if response.status_code == 200:
            reply = response.json().get("response", "").strip()
            
            # Clean response
            reply = re.sub(r"^(User:|Assistant:|You:|Me:|Human:|AI:)\s*", "", reply, flags=re.IGNORECASE).strip()
            
            # Remove any language prefixes
            reply = re.sub(r"^(मराठी|हिंदी|English|In Marathi|In Hindi):\s*", "", reply, flags=re.IGNORECASE)
            
            # Ensure it's not empty
            if reply and len(reply) > 5:
                print(f"✅ Mistral reply: {reply[:100]}...")
                return reply
        
        print(f"❌ Mistral error: {response.status_code}")
        return None
        
    except requests.exceptions.Timeout:
        print("⏱️ Mistral timeout")
        return None
    except requests.exceptions.ConnectionError:
        print("🔌 Mistral connection error")
        OLLAMA_AVAILABLE = False
        return None
    except Exception as e:
        print(f"❌ Mistral exception: {e}")
        traceback.print_exc()
        return None

# ==================== GREETING DETECTION ====================
def is_greeting(text):
    """Check if message is a greeting"""
    text_lower = text.lower().strip()
    greetings = [
        'hi', 'hello', 'hey', 'good morning', 'good evening', 'good afternoon',
        'namaste', 'namaskar', 'assalam', 'नमस्ते', 'नमस्कार',
        'हेलो', 'हाय', 'सलाम'
    ]
    
    # Also check for very short messages that could be greetings
    if len(text_lower) <= 4:
        return text_lower in ['hi', 'hey', 'हाय', 'hello']
    
    return any(g in text_lower for g in greetings)

def handle_greeting(language):
    """Generate greeting response"""
    greetings = {
        "marathi": "नमस्ते! 👋 मी सिक्योर बँक AI आहे. मी तुम्हाला कार, होम किंवा व्यक्तिगत लोनबद्दल मदत करू शकते. तुमचा पगार बताल?",
        "hindi": "नमस्ते! 👋 मैं Secur Bank AI हूँ। मैं कार, होम या व्यक्तिगत लोन के बारे में मदद कर सकता हूँ। आप कितना कमाते हैं?",
        "english": "Hello! 👋 I'm Secur Bank AI. I can help you find car, home, or personal loans. What's your monthly salary?"
    }
    return f'<div class="ai-response"><p>{greetings.get(language, greetings["english"])}</p></div>'

# ==================== MAIN RESPONSE GENERATOR ====================
def generate_response(user_message):
    """Generate appropriate response based on message type"""
    try:
        print(f"\n{'='*60}")
        print(f"📥 User: {user_message}")
        
        language = detect_language(user_message)
        print(f"🌐 Language: {language}")
        
        # 1️⃣ CHECK FOR GREETINGS
        if is_greeting(user_message):
            print("👋 Greeting detected")
            return handle_greeting(language)
        
        # 2️⃣ CHECK FOR LOAN QUERIES WITH SALARY
        if is_loan_query(user_message):
            print("✅ Loan query detected")
            salary = extract_salary(user_message)
            
            if salary:  # ONLY use CSV if we have a salary
                csv_response = handle_bank_query(user_message, language)
                if csv_response:
                    print(f"📤 CSV response generated")
                    return csv_response
                print("⚠️ CSV no match, falling to Mistral")
            else:
                print("⚠️ Loan query without salary, using Mistral")
        
        # 3️⃣ ALL OTHER QUESTIONS → MISTRAL
        print("✅ Using Mistral for response")
        mistral_reply = get_mistral_response(user_message, language)
        
        if mistral_reply:
            return f'<div class="ai-response"><p>{mistral_reply}</p></div>'
        
        # 4️⃣ FALLBACK RESPONSE (with better messages when Mistral fails)
        fallbacks = {
            "marathi": f"क्षमा करा, मी तुमचा प्रश्न समजू शकलो नाही. कृपया तुमचा पगार सांगून पुन्हा प्रयत्न करा. उदा: 'माझा पगार ५०००० आहे, कार लोन हवा'",
            "hindi": f"क्षमा करें, मैं आपका प्रश्न समझ नहीं पाया। कृपया अपना वेतन बताकर फिर से पूछें। उदाहरण: 'मुझे ५०००० मिलता है, कार लोन चाहिए'",
            "english": f"I can help you find loans if you tell me your salary! For example: 'I earn 40000, need car loan' or ask me about banking services."
        }
        
        # Check if Ollama is running
        if not OLLAMA_AVAILABLE:
            ollama_msg = {
                "marathi": "माझी AI सेवा सुरू नाही आहे. कृपया 'ollama serve' कमांड चालू करा.",
                "hindi": "मेरी AI सेवा शुरू नहीं है। कृपया 'ollama serve' कमांड चलाएँ।",
                "english": "My AI service needs to be started. Please run 'ollama serve' in terminal."
            }
            return f'<div class="ai-response"><p>{ollama_msg.get(language, ollama_msg["english"])}</p></div>'
        
        return f'<div class="ai-response"><p>{fallbacks.get(language, fallbacks["english"])}</p></div>'
        
    except Exception as e:
        print(f"❌ FATAL ERROR: {e}")
        traceback.print_exc()
        return '<div class="ai-response"><p>⚠️ Service temporarily unavailable. Please try again.</p></div>'

# ==================== DJANGO VIEWS ====================
def chat_page(request):
    """Render chat page"""
    return render(request, "chat.html")

@csrf_exempt
def chat_api(request):
    """Chat API endpoint"""
    try:
        if request.method != 'POST':
            return JsonResponse({
                "reply": '<div class="ai-response"><p>❌ Invalid request method</p></div>'
            }, status=405)
        
        data = json.loads(request.body.decode("utf-8"))
        user_message = data.get("message", "").strip()
        
        if not user_message:
            return JsonResponse({
                "reply": '<div class="ai-response"><p>कृपया संदेश लिखें! 😊</p></div>'
            }, status=400)
        
        # Health check
        if user_message.lower() in ["ping", "pong", "check"]:
            return JsonResponse({"reply": '<div class="ai-response"><p>✅ Online</p></div>'})
        
        print(f"\n{'='*60}")
        print(f"📨 Processing: {user_message[:50]}...")
        
        response = generate_response(user_message)
        
        print(f"{'='*60}\n")
        
        return JsonResponse({"reply": response}, safe=False)
        
    except json.JSONDecodeError:
        return JsonResponse({
            "reply": '<div class="ai-response"><p>❌ Invalid request format</p></div>'
        }, status=400)
    except Exception as e:
        print(f"❌ API ERROR: {e}")
        traceback.print_exc()
        return JsonResponse({
            "reply": '<div class="ai-response"><p>⚠️ Server error. Please try again.</p></div>'
        }, status=500)