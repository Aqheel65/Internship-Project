"""
Customer Service Chatbot
=========================
A hybrid rule-based + simple NLP chatbot for answering common customer
service queries (order status, refunds, shipping, hours, contact info,
complaints, greetings, etc.)

Approach
--------
1. RULE-BASED LAYER: exact keyword/pattern matching for fast, reliable
   answers to very common phrasings.
2. SIMPLE NLP LAYER: if no rule matches, we fall back to TF-IDF +
   cosine similarity to find the closest known intent based on meaning
   of the words used (not just exact keywords). This is a lightweight,
   classic NLP technique (bag-of-words / TF-IDF vectorization).
3. FALLBACK: if similarity is too low, the bot asks the user to
   rephrase or offers to connect to a human agent.

Run:
    python chatbot.py

No internet / external API required — everything runs locally.
"""

import re
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------
# 1. KNOWLEDGE BASE: intents, example training phrases, and responses
# ---------------------------------------------------------------------
INTENTS = {
    "greeting": {
        "examples": [
            "hi", "hello", "hey", "good morning", "good afternoon",
            "is anyone there", "hey there", "howdy"
        ],
        "responses": [
            "Hello! Welcome to our support chat. How can I help you today?",
            "Hi there! What can I do for you today?"
        ]
    },
    "goodbye": {
        "examples": [
            "bye", "goodbye", "see you later", "talk to you later",
            "thanks bye", "that's all", "close chat"
        ],
        "responses": [
            "Thanks for reaching out! Have a great day.",
            "Goodbye! Feel free to come back if you need anything else."
        ]
    },
    "thanks": {
        "examples": [
            "thank you", "thanks", "thanks a lot", "appreciate it",
            "thank you so much"
        ],
        "responses": [
            "You're welcome! Is there anything else I can help with?",
            "Happy to help!"
        ]
    },
    "order_status": {
        "examples": [
            "where is my order", "track my order", "order status",
            "when will my package arrive", "has my order shipped",
            "delivery status", "track my package", "where is my package"
        ],
        "responses": [
            "I can help with that! Please share your order ID "
            "(e.g., ORD12345) and I'll look up the latest status."
        ]
    },
    "refund": {
        "examples": [
            "i want a refund", "how do i get a refund", "refund policy",
            "cancel my order and refund", "money back", "return my item",
            "how to return a product"
        ],
        "responses": [
            "Our refund policy allows returns within 30 days of "
            "delivery. To start a refund, please provide your order ID "
            "and reason for return."
        ]
    },
    "shipping_info": {
        "examples": [
            "how long does shipping take", "shipping cost",
            "do you ship internationally", "delivery time",
            "shipping options", "how much is delivery"
        ],
        "responses": [
            "Standard shipping takes 3-5 business days and express "
            "shipping takes 1-2 business days. We currently ship to "
            "over 40 countries."
        ]
    },
    "payment_issue": {
        "examples": [
            "payment failed", "my card was declined", "double charged",
            "payment not going through", "billing issue",
            "i was charged twice"
        ],
        "responses": [
            "I'm sorry about that. Please share the order ID and the "
            "last 4 digits of the payment method used, and I'll escalate "
            "this to our billing team."
        ]
    },
    "business_hours": {
        "examples": [
            "what are your business hours", "when are you open",
            "office hours", "are you open now", "working hours",
            "what time do you open", "what time do you close",
            "when do you close", "what are your timings"
        ],
        "responses": [
            "Our support team is available Monday to Saturday, "
            "9 AM to 8 PM (local time). We're closed on public holidays."
        ]
    },
    "contact_human": {
        "examples": [
            "talk to a human", "connect me to an agent",
            "i want to speak to a representative", "real person",
            "customer service number", "human agent"
        ],
        "responses": [
            "Sure, I can connect you to a live agent. Please hold while "
            "I transfer this chat, or call us at 1-800-555-0199."
        ]
    },
    "complaint": {
        "examples": [
            "i am not happy", "this is a bad service", "i want to complain",
            "my product is damaged", "i received a wrong item",
            "very disappointed", "this is unacceptable"
        ],
        "responses": [
            "I'm really sorry to hear that. Your feedback matters to us. "
            "Could you share your order ID and a brief description of the "
            "issue so we can make this right?"
        ]
    },
    "product_info": {
        "examples": [
            "tell me about your products", "what do you sell",
            "product details", "do you have this in stock",
            "is this item available"
        ],
        "responses": [
            "We offer a wide range of products across categories. Could "
            "you tell me the specific product name so I can check "
            "availability and details?"
        ]
    },
}

FALLBACK_RESPONSES = [
    "I'm sorry, I didn't quite understand that. Could you rephrase it, "
    "or type 'agent' to talk to a human representative?",
    "Hmm, I'm not sure about that one. Try asking about orders, refunds, "
    "shipping, payments, or business hours."
]

SIMILARITY_THRESHOLD = 0.25  # below this, we treat it as "unknown"


class CustomerServiceChatbot:
    def __init__(self, intents=INTENTS):
        self.intents = intents
        self.tag_list = []       # intent name for each training example
        self.corpus = []         # training example texts
        for tag, data in intents.items():
            for example in data["examples"]:
                self.corpus.append(self._clean(example))
                self.tag_list.append(tag)

        # Build TF-IDF vectorizer over all training phrases
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus)

    @staticmethod
    def _clean(text):
        text = text.lower().strip()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        return text

    def rule_based_match(self, text):
        """Fast path: direct substring/keyword matching for very common
        exact phrases. Returns intent tag or None."""
        cleaned = self._clean(text)
        for tag, data in self.intents.items():
            for example in data["examples"]:
                if self._clean(example) == cleaned:
                    return tag
        # simple keyword rules for high-confidence shortcuts
        keyword_rules = {
            "order_status": ["track", "order status", "where is my order", "where is my package"],
            "refund": ["refund", "return"],
            "payment_issue": ["declined", "charged twice", "double charged", "payment failed"],
            "contact_human": ["human", "agent", "representative"],
        }
        for tag, keywords in keyword_rules.items():
            if any(k in cleaned for k in keywords):
                return tag
        return None

    def nlp_match(self, text):
        """Fallback path: TF-IDF + cosine similarity to find closest
        known intent. Returns (intent_tag, similarity_score)."""
        cleaned = self._clean(text)
        vec = self.vectorizer.transform([cleaned])
        sims = cosine_similarity(vec, self.tfidf_matrix).flatten()
        best_idx = sims.argmax()
        best_score = sims[best_idx]
        best_tag = self.tag_list[best_idx]
        return best_tag, best_score

    def get_response(self, text):
        if not text.strip():
            return "Could you please type your question?"

        # 1. Try rule-based matching first (fast, precise)
        tag = self.rule_based_match(text)

        # 2. Fall back to NLP similarity matching
        if tag is None:
            tag, score = self.nlp_match(text)
            if score < SIMILARITY_THRESHOLD:
                return random.choice(FALLBACK_RESPONSES)

        return random.choice(self.intents[tag]["responses"])


def run_cli():
    bot = CustomerServiceChatbot()
    print("=" * 60)
    print(" Customer Service Chatbot (type 'quit' to exit)")
    print("=" * 60)
    print("Bot: Hello! Welcome to our support chat. How can I help you today?")

    while True:
        try:
            user_input = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nBot: Goodbye!")
            break

        if user_input.lower().strip() in ("quit", "exit"):
            print("Bot: Goodbye! Have a great day.")
            break

        response = bot.get_response(user_input)
        print(f"Bot: {response}")


if __name__ == "__main__":
    run_cli()
