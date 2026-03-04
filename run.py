from flask import Flask, render_template, request, redirect, url_for, send_file, jsonify
import os
import csv
import sqlite3
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
import requests
import numpy as np
import nltk
from nltk.corpus import wordnet
from sentence_transformers import SentenceTransformer



app = Flask(__name__)

# Load QA Dataset for Chatbot
qa_df = pd.read_csv("data/qa_dataset.csv")

questions = qa_df["Instruction"].tolist()
answers = qa_df["Response"].tolist()

# Load sentence transformer model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# Create embeddings for all stored questions
question_embeddings = embedding_model.encode(questions)

'''# Ollama API URL
OLLAMA_API_URL = "http://localhost:11434/api/generate"

# Use Tejas Mankweshwar's LegalSathi model
MODEL_NAME = "tejasmankweshwar/legalsathi"'''

# Load Constitution of India CSV
csv_file = "data/Constitution Of India.csv"
constitution_df = pd.read_csv(csv_file)

# Download wordnet if not already available
try:
    wordnet.synsets('test')
except LookupError:
    nltk.download('wordnet')

# Fetch cases from SQLite DB
def fetch_cases():
    conn = sqlite3.connect("data/lara_cases.db")
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, citation, court_name, judge_name, case_number,
        plaintiff, defendant, date_of_judgment, 
        reference_of_acts_and_judgments, head_notes, judgment FROM cases
    """)
    cases = cursor.fetchall()
    conn.close()
    return cases

# Get ALL synonyms for a word using WordNet
def get_synonyms(word):
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace('_', ' ')
            if synonym != word and len(synonym) > 2:  # Exclude the original word and very short words
                synonyms.add(synonym)
    return list(synonyms)

# Expand query with ALL synonyms and return both expanded query and synonym mapping
def expand_query_with_synonyms(query):
    words = query.lower().split()
    expanded_query = query
    synonym_map = {}  # Dictionary to track which word has which synonyms
    
    # Get synonyms for each word and add them to the query
    for word in words:
        if len(word) > 3:  # Only get synonyms for words longer than 3 characters
            synonyms = get_synonyms(word)
            # Include ALL synonyms
            if synonyms:
                synonym_map[word] = synonyms
                for synonym in synonyms:
                    expanded_query += f" {synonym}"
    
    return expanded_query, synonym_map

# Highlight full query in the headnotes
def highlight_query(text, query_terms):
    highlighted_text = text
    for term in query_terms:
        if term.strip():  # Skip empty terms
            regex = re.compile(re.escape(term), re.IGNORECASE)
            if regex.search(highlighted_text):  # Check if term exists in the text
                highlighted_text = regex.sub(lambda match: f"<mark>{match.group(0)}</mark>", highlighted_text)
    
    # If no terms were highlighted, return None
    if "<mark>" not in highlighted_text:
        return None
    
    return highlighted_text

# Search function with ALL synonym expansion and filtering - NO RESULT LIMIT
def search_cases(query):
    cases = fetch_cases()
    if not cases or not query:
        return [], {}
    
    # Original query terms for highlighting
    original_terms = [term.strip() for term in query.split() if term.strip()]
    
    # Expand query with ALL synonyms
    expanded_query, synonym_map = expand_query_with_synonyms(query)
    
    # Get all terms including synonyms for highlighting
    all_terms = [term.strip() for term in expanded_query.split() if term.strip()]
    
    case_texts = [case[9] for case in cases]  # Head Notes only
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(case_texts)
    
    query_vector = vectorizer.transform([expanded_query])
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
    
    ranked_cases = sorted(zip(similarity_scores, cases), reverse=True, key=lambda x: x[0])
    
    # Filter cases where the original query or its synonyms are found in the headnotes
    # NO RESULT LIMIT - return all matching cases
    filtered_results = []
    for score, case in ranked_cases:
        if score > 0:
            highlighted_headnote = highlight_query(case[9], all_terms)
            if highlighted_headnote:
                filtered_results.append((score, case[:9] + (highlighted_headnote,) + case[10:]))
    
    return filtered_results, synonym_map

@app.route("/", methods=["GET", "POST"])
def homepage():
    return render_template("homepage.html")

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/team')
def team():
    return render_template('team.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route("/acts", methods=["GET", "POST"])
def acts_view():
    return render_template("acts_page.html")

# Constitution of India Search
@app.route('/articles', methods=['GET'])
def articles_home():
    return render_template('articles_page.html')

@app.route('/search_article', methods=['POST'])
def search_article():
    article_number = request.form.get('article_number')
    
    # Search for the article
    result = constitution_df[constitution_df['Article_No'].astype(str) == article_number]

    if not result.empty:
        article_content = result.iloc[0].to_dict()
        return render_template('article_details.html', article=article_content)
    else:
        return render_template('article_details.html', error="Article not found.")

# Judgements Search
@app.route("/judgements", methods=["GET", "POST"])
def judgements():
    query = request.form.get("all_words", "").strip() if request.method == "POST" else request.args.get("all_words", "").strip()
    page = int(request.args.get("page", 1))
    per_page = 10  # Show 10 results per page
    
    results = []
    synonym_map = {}
    
    if query:
        results, synonym_map = search_cases(query)  # No limit specified
    
    total_results = len(results)
    
    start_idx = (page - 1) * per_page
    end_idx = start_idx + per_page
    paginated_results = results[start_idx:end_idx]
    
    next_page = page + 1 if end_idx < total_results else None
    prev_page = page - 1 if start_idx > 0 else None
    
    total_pages = (total_results // per_page) + (1 if total_results % per_page else 0)
    start_page = max(1, page - 2)
    end_page = min(total_pages, start_page + 4)
    
    return render_template("judgement_page.html", 
                           results=paginated_results, 
                           total_results=total_results, 
                           query=query, 
                           synonym_map=synonym_map,
                           page=page, 
                           next_page=next_page, 
                           prev_page=prev_page, 
                           total_pages=total_pages, 
                           start_page=start_page, 
                           end_page=end_page)

@app.route("/case/<int:case_id>")
def case_details(case_id):
    conn = sqlite3.connect("data/lara_cases.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM cases WHERE id = ?", (case_id,))
    case = cursor.fetchone()
    conn.close()
    
    if case:
        return render_template("case_details.html", case=case)
    else:
        return "Case not found", 404

# Load Legal Glossary from CSV
def load_definitions_from_csv(file_path):
    """Load the CSV file with legal terms and definitions."""
    definitions = {}
    if os.path.exists(file_path):
        with open(file_path, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                term = row['term'].strip().lower()  # Normalize the term for case-insensitivity
                description = row['description'].strip()  # Get the description for the term
                definitions[term] = description  # Store the term and description
    return definitions

# Load the dataset when the app starts
glossary_file = "data/legal_glossary.csv"
definitions_dict = load_definitions_from_csv(glossary_file)

@app.route("/words", methods=["GET", "POST"])
def words_page():
    definition = None
    term = None
    if request.method == "POST":
        term = request.form.get("query", "").strip().lower()  # Normalize the input term
        if term:
            definition = definitions_dict.get(term, "No matches found.")  # Check the glossary
    
    return render_template("words_page.html", query=term, definition=definition)

@app.route("/forms")
def forms_view():
    return render_template("forms_page.html")

@app.route("/qlara", methods=["GET"])
def qlara():
    """Render the chatbot page."""
    return render_template("chatbot.html")

@app.route("/qlara/chat", methods=["POST"])
def qlara_chat():
    query = request.json.get("query", "").strip()

    if not query:
        return jsonify({"response": "Please enter a valid legal question."})

    # Convert user query into embedding
    query_embedding = embedding_model.encode([query])

    # Compute similarity with stored questions
    similarities = cosine_similarity(query_embedding, question_embeddings)[0]

    best_index = np.argmax(similarities)
    best_answer = answers[best_index]
    confidence = similarities[best_index]

    # Confidence threshold check
    if confidence < 0.40:
        return jsonify({
            "response": "I'm not fully confident about this legal query. Please consult a legal expert for precise advice."
        })

    response_text = f"""
Legal AI Response:

{best_answer}

Confidence Score: {confidence:.2f}
"""

    return jsonify({"response": response_text})


'''@app.route("/qlara/chat", methods=["POST"])
def qlara_chat():
    """Handle user queries and return JSON response."""
    query = request.json.get("query", "").strip()
    if not query:
        return jsonify({"response": "Please enter a valid question."})

    # Instruction to keep AI responses professional
    instruction = "You are an AI legal assistant. Answer professionally and accurately. Do not mention your name."
    modified_query = f"{instruction}\n\nUser: {query}\nAI:"

    payload = {"model": MODEL_NAME, "prompt": modified_query, "stream": False}
    response = requests.post(OLLAMA_API_URL, json=payload)

    if response.status_code == 200:
        response_text = response.json().get("response", "No response received.")
    else:
        response_text = "Error: Could not fetch response."

    return jsonify({"response": response_text})'''


if __name__ == "__main__":
    app.run(debug=True)
