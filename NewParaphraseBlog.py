from flask import Flask, request, jsonify
import openai
from bs4 import BeautifulSoup
import random, requests, json
import re, os, math, time
from python_rdrsegmenter import load_segmenter
from dotenv import load_dotenv
import nltk
import uuid
import logging
import difflib

load_dotenv(".env")

# Cấu hình logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Tải dữ liệu tokenizer nếu cần
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

app = Flask(__name__)

# Khởi tạo segmenter một lần duy nhất
segmenter = load_segmenter()

def preserve_capitalization(original_word, replacement_word):
    """
    Bảo toàn định dạng viết hoa của từ gốc khi thay thế
    - Nếu từ gốc viết hoa chữ cái đầu -> từ thay thế cũng viết hoa chữ cái đầu
    - Nếu từ gốc viết hoa toàn bộ -> từ thay thế cũng viết hoa toàn bộ
    - Nếu từ gốc viết thường -> từ thay thế cũng viết thường
    """
    if not original_word or not replacement_word:
        return replacement_word
    
    # Trường hợp viết hoa toàn bộ
    if original_word.isupper():
        return replacement_word.upper()
    
    # Trường hợp viết hoa chữ cái đầu
    elif original_word[0].isupper() and len(original_word) > 1 and original_word[1:].islower():
        return replacement_word.capitalize()
    
    # Trường hợp viết thường hoặc mixed case
    else:
        return replacement_word.lower()

def count_word_changes(original, new):
    """Đếm số từ thay đổi giữa hai câu"""
    original_words = original.split()
    new_words = new.split()
    
    # Sử dụng difflib để so sánh
    matcher = difflib.SequenceMatcher(None, original_words, new_words)
    changes = 0
    
    for opcode in matcher.get_opcodes():
        tag, i1, i2, j1, j2 = opcode
        if tag != 'equal':
            changes += max(i2 - i1, j2 - j1)
    
    return changes

def log_change(change_log, original_word, replaced_word, sentence_context, source_type="DICTIONARY", change_count=1):
    """Ghi lại thay đổi từ vào danh sách log"""
    change_log.append({
        'original': original_word,
        'replaced': replaced_word,
        'context': sentence_context,
        'source': source_type,
        'change_count': change_count
    })

def write_changes_to_file(change_log, request_id):
    """Ghi tất cả thay đổi ra file với tên duy nhất cho mỗi request"""
    if not change_log:
        logger.info("Không có thay đổi nào để ghi vào file")
        return None, ""

    try:
        filename = f'change_blog.txt'
        changes_detail = ""  # Biến để lưu chi tiết thay đổi
        
        with open(filename, 'w', encoding='utf-8') as f:
            # Header
            f.write("╔" + "═" * 134 + "╗\n")
            f.write("║" + " " * 55 + "BÁO CÁO THAY ĐỔI VĂN BẢN" + " " * 55 + "║\n")
            f.write("╠" + "═" * 134  + "╣\n")
            f.write("║ STT ║ TỪ GỐC".ljust(36) + "║ TỪ ĐÃ SỬA".ljust(30) + "║ NGUỒN".ljust(15) + "║ THAY ĐỔI".ljust(11) + "║ NGỮ CẢNH".ljust(43) + "║\n")
            f.write("╠═════╬" + "═" * 29 + "╬" + "═" * 29 + "╬" + "═" * 14 + "╬" + "═" * 10 + "╬" + "═" * 42 + "╣\n")
            
            # Thống kê
            dict_changes = sum(c['change_count'] for c in change_log if c['source'] == 'DICTIONARY')
            ai_changes = sum(c['change_count'] for c in change_log if c['source'] == 'AI_API')
            total_changes = dict_changes + ai_changes
            
            # Dữ liệu thay đổi
            for i, change in enumerate(change_log, 1):
                # Giữ nguyên case của từ gốc như trong văn bản
                original = change['original'][:25] + ".." if len(change['original']) > 27 else change['original'].ljust(27)
                replaced = change['replaced'][:25] + ".." if len(change['replaced']) > 27 else change['replaced'].ljust(27)
                context = change['context'][:38] + ".." if len(change['context']) > 40 else change['context'].ljust(40)
                source = change['source'].ljust(12)
                change_count = str(change['change_count']).ljust(8)
                
                f.write(f"║ {str(i).ljust(3)} ║ {original} ║ {replaced} ║ {source} ║ {change_count} ║ {context} ║\n")
            
            # Footer
            f.write("╠" + "═" * 134 + "╣\n")
            summary = f"TỔNG KẾT: {total_changes} thay đổi | Từ điển: {dict_changes} | AI API: {ai_changes}"
            f.write(f"║ {summary.ljust(132)} ║\n")
            f.write("╚" + "═" * 134 + "╝\n")
            
            # Chi tiết - phần này sẽ được trả về trong biến changes
            detail_section = "\n" + "=" * 60 + " CHI TIẾT " + "=" * 60 + "\n\n"
            f.write(detail_section)
            changes_detail += detail_section
            
            for i, change in enumerate(change_log, 1):
                detail_line = f"{i}. [{change['source']}] {change['original']} → {change['replaced']}\n"
                context_line = f"   Ngữ cảnh: {change['context']}\n"
                separator_line = "-" * 100 + "\n"
                
                f.write(detail_line)
                f.write(context_line)
                f.write(separator_line)
                
                # Thêm vào biến changes_detail
                changes_detail += detail_line
                changes_detail += context_line
                changes_detail += separator_line
                
        return filename, changes_detail
        
    except Exception as e:
        logger.error(f"Lỗi khi ghi file: {e}")
        return None, ""

def is_protected_context(text, word):
    """Kiểm tra xem từ có nằm trong ngữ cảnh được bảo vệ không"""
    protected_patterns = [
        r'\bvài\s*\b',  # bảo vệ "vài" trong mọi ngữ cảnh
        r'\bvà\s+vài\b',  # bảo vệ "và" khi đứng trước "vài"
        r'\bđi\s+vào\b',  # bảo vệ "vào" trong "đi vào"
        r'\bra\s+vào\b',  # bảo vệ "vào" trong "ra vào"
        r'\bnhìn\s+vào\b',  # bảo vệ "vào" trong "nhìn vào"
        r'\bdựa\s+vào\b',  # bảo vệ "vào" trong "dựa vào"
        r'\bnhờ\s+vào\b',  # bảo vệ "vào" trong "nhờ vào"
        r'\bvào\s+lúc\b',  # bảo vệ "vào" trong "vào lúc"
        r'\bvào\s+mùa\b',  # bảo vệ "vào" trong "vào mùa"
        r'\btuy\s+nhưng\b',  # bảo vệ "nhưng" trong "tuy nhưng"
        r'\bnhưng\s+mà\b',  # bảo vệ "nhưng" trong "nhưng mà"
        r'\bnhưng\s+lại\b',  # bảo vệ "nhưng" trong "nhưng lại"
        r'\bcủa\s+ai\b',  # bảo vệ "của" trong "của ai"
        r'\bcủa\s+tôi\b',  # bảo vệ "của" trong "của tôi"
        r'\bcủa\s+bạn\b',  # bảo vệ "của" trong "của bạn"
        r'\bcủa\s+chúng\s+ta\b',  # bảo vệ "của" trong "của chúng ta"
        r'\bcủa\s+mình\b',  # bảo vệ "của" trong "của mình"
    ]
    
    word_lower = word.lower()
    text_lower = text.lower()
    
    # Tìm tất cả vị trí xuất hiện của từ
    positions = []
    start = 0
    while True:
        pos = text_lower.find(word_lower, start)
        if pos == -1:
            break
        positions.append(pos)
        start = pos + 1
    
    # Kiểm tra từng vị trí xem có nằm trong ngữ cảnh được bảo vệ không
    for pos in positions:
        for pattern in protected_patterns:
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                if match.start() <= pos <= match.end():
                    return True
    
    return False

def replace_phrases(text, data, change_log):
    """Thay thế các cụm từ trong văn bản dựa trên từ điển với bảo toàn định dạng viết hoa"""
    replaced_words = set()
    replacement_list = []
    change_count = 0

    def get_sentence_context(text, word, context_length=100):
        """Lấy ngữ cảnh xung quanh từ/cụm từ"""
        pos = text.lower().find(word.lower())
        if pos == -1:
            return text[:context_length] + "..." if len(text) > context_length else text
        
        start = max(0, pos - context_length // 2)
        end = min(len(text), pos + len(word) + context_length // 2)
        context = text[start:end]
        return ("..." if start > 0 else "") + context + ("..." if end < len(text) else "")

    def is_valid_word_match(text, word, start_pos):
        """Kiểm tra từ độc lập với cả ký tự đứng trước và sau"""
        word_len = len(word)
        end_pos = start_pos + word_len
        
        # Kiểm tra ký tự đứng trước
        if start_pos > 0:
            prev_char = text[start_pos - 1]
            # Kiểm tra nếu ký tự trước là chữ cái hoặc ký tự tiếng Việt
            if prev_char.isalpha() or prev_char in 'áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđĐ':
                return False
        
        # Kiểm tra ký tự đứng sau
        if end_pos < len(text):
            next_char = text[end_pos]
            # Kiểm tra nếu ký tự sau là chữ cái hoặc ký tự tiếng Việt
            if next_char.isalpha() or next_char in 'áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđĐ':
                return False
                
        return True
    
    # Ưu tiên cụm từ dài trước
    phrases = sorted(data.keys(), key=len, reverse=True)
    
    for phrase in phrases:
        # Kiểm tra xem từ này đã được thay thế chưa (so sánh lowercase)
        if phrase.lower() in replaced_words:
            continue
            
        if is_protected_context(text, phrase):
            continue
        
        # Lọc các từ thay thế khác với từ gốc (so sánh lowercase)    
        replacements = [w for w in data[phrase] if w.lower() != phrase.lower()]
        if not replacements:
            continue
            
        replacement = random.choice(replacements)
        text_lower = text.lower()
        phrase_lower = phrase.lower()  # Từ điển luôn được so sánh bằng lowercase
        new_text = ""
        last_end = 0
        match_count = 0
        
        # Tìm và thay thế tất cả occurrences
        start_pos = 0
        while start_pos < len(text):
            pos = text_lower.find(phrase_lower, start_pos)
            if pos == -1:
                break
                
            if is_valid_word_match(text, phrase_lower, pos):
                # Lấy từ gốc với định dạng viết hoa nguyên bản từ văn bản
                original_word_with_case = text[pos:pos + len(phrase)]
                
                # Áp dụng định dạng viết hoa cho từ thay thế
                formatted_replacement = preserve_capitalization(original_word_with_case, replacement)
                
                new_text += text[last_end:pos] + formatted_replacement
                last_end = pos + len(phrase)
                match_count += 1
                
                if match_count == 1:  # Chỉ log lần đầu với case gốc
                    context = get_sentence_context(text, original_word_with_case)
                    log_change(change_log, original_word_with_case, formatted_replacement, context, "DICTIONARY", 1)
                
                start_pos = pos + len(phrase)  # Nhảy đến sau từ vừa thay thế
            else:
                start_pos = pos + 1  # Tiếp tục tìm kiếm
        
        new_text += text[last_end:]
        
        if match_count > 0:
            # Đánh dấu từ đã thay thế (dùng lowercase để so sánh)
            replaced_words.add(phrase.lower())
            replaced_words.add(replacement.lower())
            replacement_list.append(replacement)
            change_count += match_count
            text = new_text

    return text, change_count, replacement_list

def paraphrase_with_ai(paragraph, api_key, max_changes_needed):
    """Sử dụng AI để diễn đạt lại đoạn văn"""
    max_changes_needed = max(1, max_changes_needed-3)  # Đảm bảo ít nhất 1 từ được thay đổi
    client = openai.OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

    try:
        response = client.chat.completions.create(
            model="mistralai/mistral-small-3.2-24b-instruct:free",
            messages=[
                {
                    "role": "system", 
                    "content": (
                        "Bạn là trợ lý viết lại văn bản tiếng Việt. "
                        "Hãy thay thế CHỈ MỘT VÀI TỪ (tối đa {max_changes_needed} từ) "
                        "bằng từ đồng nghĩa nhưng giữ nguyên hoàn toàn ý nghĩa và cấu trúc câu. "
                        "KHÔNG thay đổi: thuật ngữ chuyên môn, tên riêng, cấu trúc ngữ pháp. "
                        "và các thành ngữ cố định."
                    ).format(max_changes_needed=max_changes_needed)
                },
                {
                    "role": "user", 
                    "content": (
                        "THAY ĐỔI TỐI THIỂU: Chỉ thay thế {max_changes_needed} từ bằng từ đồng nghĩa.\n"
                        "GIỮ NGUYÊN: Ý nghĩa, cấu trúc câu, thuật ngữ, tên riêng.\n"
                        "Nội dung gốc:\n{paragraph}\n\n"
                        "Chỉ trả về kết quả sau khi thay thế, không giải thích thêm."
                    ).format(max_changes_needed=max_changes_needed, paragraph=paragraph)
                }
            ],
            temperature=0.1,  # Giảm nhiệt độ để ít sáng tạo hơn
            max_tokens=1024
        )
        
        return response.choices[0].message.content.strip() if response.choices else paragraph
        
    except Exception as e:
        logger.error(f"Lỗi khi gọi AI API: {e}")
        return paragraph

@app.route('/ParaphraseBlog', methods=['POST'])
def paraphrase_html_content():
    """Xử lý paraphrase nội dung HTML"""
    start_time = time.time()
    request_id = uuid.uuid4().hex[:8]
    change_log = []
    
    html_input = request.form.get('html_content', '')
    paraphrase_percent = float(request.form.get('paraphrase_percent', 1))
    
    if not html_input:
        return jsonify({'error': 'Thiếu nội dung HTML'}), 400

    if html_input.startswith(('http://', 'https://')):
        try:
            response = requests.get(html_input, timeout=10)
            response.raise_for_status()
            html_content = response.text
        except Exception as e:
            logger.error(f"Lỗi khi tải URL {html_input}: {str(e)}")
            return jsonify({'error': f'Lỗi khi tải URL: {str(e)}'}), 400
    else:
        html_content = html_input

    soup = BeautifulSoup(html_content, 'html.parser')
    
    total_words = 0
    text_tags = []
    for tag in soup.find_all(string=True):
        if tag.parent.name not in ['script', 'style'] and tag.strip():
            clean_text = re.sub(r'\s+', ' ', tag.strip())
            word_count = len(clean_text.split())
            if word_count > 20:
                total_words += word_count
                text_tags.append(tag)
    
    if total_words == 0:
        logger.warning("Không tìm thấy nội dung văn bản đủ dài để xử lý")
        return jsonify({'error': 'Không tìm thấy nội dung văn bản đủ dài'}), 400
    
    target_changes = max(1, int(total_words * (paraphrase_percent / 100)))
    logger.info(f"Tổng số từ: {total_words}, Mục tiêu thay đổi: {target_changes}")
    
    try:
        with open('conjunction.json', 'r', encoding='utf-8') as f:
            synonym_dict = json.load(f)
    except Exception as e:
        logger.error(f"Lỗi khi tải từ điển: {e}")
        return jsonify({'error': f'Lỗi khi tải từ điển: {str(e)}'}), 500
    
    current_changes = 0
    processed_words = set()
    
    # Tạo bản sao của các thẻ gốc để sử dụng sau này
    original_tags = [tag for tag in text_tags]
    
    # Thực hiện thay thế trên các đoạn văn
    for tag in text_tags:
        if current_changes >= target_changes:
            logger.info(f"Đã đạt mục tiêu thay đổi: {current_changes}/{target_changes}")
            break
            
        original_text = tag.string
        new_text, changes, new_words = replace_phrases(original_text, synonym_dict, change_log)
        
        if new_text != original_text:
            tag.replace_with(new_text)
            current_changes += changes
            processed_words.update(new_words)
    
    # Xử lý bổ sung bằng AI nếu cần
    if current_changes < target_changes * 0.85:
        remaining_changes = target_changes - current_changes
        logger.info(f"Chưa đủ thay đổi ({current_changes}/{target_changes}), bổ sung bằng AI")
        candidate_paragraphs = []
        candidate_indices = []
        
        # Tìm các đoạn văn chưa được xử lý
        for i, tag in enumerate(original_tags):
            if tag.string and not any(word in tag.string for word in processed_words):
                candidate_paragraphs.append(tag.string)
                candidate_indices.append(i)
                if len(candidate_paragraphs) >= 3:
                    break
        if candidate_paragraphs:
            ai_input = "\n\n".join([
            f"Câu {i+1}: {p}" for i, p in enumerate(candidate_paragraphs)
            ])
        # Paraphrase bằng AI
            # ai_output = paraphrase_with_ai(ai_input, os.getenv("API_LLM_KEY"), remaining_changes)

        if candidate_paragraphs:
            ai_input = "\n\n".join([f"Câu {i+1}: {p}" for i, p in enumerate(candidate_paragraphs)])
            ai_output = paraphrase_with_ai(ai_input, os.getenv("API_LLM_KEY"), remaining_changes)
            
            if ai_output:  # Kiểm tra xem ai_output có giá trị không
                ai_results = {}
                for line in ai_output.split('\n'):
                    if ':' in line:
                        parts = line.split(':', 1)
                        key = parts[0].strip()
                        value = parts[1].strip()
                        ai_results[key] = value
        
        # Phân tích kết quả AI
        # ai_results = {}
        # for line in ai_output.split('\n'):
        #     if ':' in line:
        #         parts = line.split(':', 1)
        #         key = parts[0].strip()
        #         value = parts[1].strip()
        #         ai_results[key] = value
        
        # Áp dụng kết quả vào HTML
        for i, original_index in enumerate(candidate_indices):
            if i >= len(text_tags):
                continue
                
            key = f"Câu {i+1}"
            if key in ai_results:
                original_content = candidate_paragraphs[i]
                new_content = ai_results[key]
                
                if new_content != original_content:
                    # Tính số từ thay đổi
                    word_changes = count_word_changes(original_content, new_content)
                    if word_changes > remaining_changes:
                        logger.warning(f"AI thay đổi quá mức ({word_changes} > {remaining_changes}), điều chỉnh lại")
                    # Tìm thẻ hiện tại trong soup
                    current_tag = text_tags[original_index]
                    if current_tag in soup.findAll(string=True):
                        # Ghi log thay đổi AI
                        context = original_content[:100] + "..." if len(original_content) > 100 else original_content
                        log_change(change_log, 
                                f"[CÂU {i+1} GỐC]", 
                                f"[CÂU {i+1} AI]", 
                                context, 
                                "AI_API",
                                word_changes)
                        
                        # Cập nhật nội dung
                        current_tag.replace_with(new_content)
                        current_changes += word_changes
                        logger.info(f"Đã cập nhật nội dung từ AI cho câu {i+1}, thay đổi {word_changes} từ")
    
    # Sửa đổi: trả về cả filename và changes_detail
    log_filename, changes_detail = write_changes_to_file(change_log, request_id)
    
    # Tính tổng số thay đổi
    dict_changes = sum(c['change_count'] for c in change_log if c['source'] == 'DICTIONARY')
    ai_changes = sum(c['change_count'] for c in change_log if c['source'] == 'AI_API')
    total_changes = dict_changes + ai_changes
    
    processing_time = time.time() - start_time
    return jsonify({
        'html_paraphrased': str(soup),
        'changes': changes_detail,  # Thêm biến changes mới
        # 'total_changes': total_changes,
        # 'dictionary_changes': dict_changes,
        # 'ai_changes': ai_changes,
        # 'change_log_file': log_filename or 'none',
        # 'processing_time': f"{processing_time:.2f} giây",
        # 'request_id': request_id
    })

@app.route('/')
def home():
    return 'Dịch vụ Paraphrase HTML'

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5466, debug=True)