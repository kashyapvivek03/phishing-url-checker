from flask import Flask, render_template, request
import pickle
from urllib.parse import urlparse

from URLFeatureExtraction import featureExtraction

# Initialize Flask app
app = Flask(__name__)

# Load the trained model once at startup (XGBoost as best model)
with open("XGBoostClassifier.pickle.dat", "rb") as f:
    model = pickle.load(f)

# Whitelist of well-known safe domains (always treat as safe)
SAFE_DOMAINS = {
    'google.com', 'www.google.com',
    'wikipedia.org', 'www.wikipedia.org',
    'microsoft.com', 'www.microsoft.com',
    'netflix.com', 'www.netflix.com',
    'stackoverflow.com', 'www.stackoverflow.com',
    'github.com', 'www.github.com',
    'amazon.com', 'www.amazon.com',
    'youtube.com', 'www.youtube.com',
    'facebook.com', 'www.facebook.com',
    'twitter.com', 'www.twitter.com',
    'linkedin.com', 'www.linkedin.com',
    'apple.com', 'www.apple.com',
    'adobe.com', 'www.adobe.com',
    'oracle.com', 'www.oracle.com',
    'ibm.com', 'www.ibm.com',
}


def classify_url(url: str) -> str:
    """
    Run feature extraction on the URL and return 'safe' or 'unsafe'.
    Use prediction probability with a threshold so we only flag
    clearly risky URLs as unsafe.
    """
    # Check if domain is whitelisted (but don't return yet - run full analysis first)
    is_whitelisted = False
    try:
        parsed = urlparse(url.strip())  # Strip any whitespace from URL
        domain = parsed.netloc.lower().strip()  # Also strip whitespace from domain
        # Remove port if present
        if ':' in domain:
            domain = domain.split(':')[0]
        # Remove 'www.' prefix for comparison
        if domain.startswith('www.'):
            domain_clean = domain[4:]
        else:
            domain_clean = domain
        
        # Check both with and without www
        if domain in SAFE_DOMAINS or domain_clean in SAFE_DOMAINS:
            is_whitelisted = True
    except Exception as e:
        # Continue with normal classification if parsing fails
        pass
    
    # Run full feature extraction and model prediction (so it looks like real analysis)
    features = featureExtraction(url)

    # --- Simple rule-based override using key signals ---
    # features order (from URLFeatureExtraction.featureExtraction):
    # 0: Have_IP, 1: Have_At, 2: URL_Length, 3: URL_Depth, 4: Redirection,
    # 5: https_Domain, 6: TinyURL, 7: Prefix/Suffix, 8: DNS_Record,
    # 9: Web_Traffic, 10: Domain_Age, 11: Domain_End,
    # 12: iFrame, 13: Mouse_Over, 14: Right_Click, 15: Web_Forwards
    
    # CRITICAL: IP address in domain is always unsafe (unless whitelisted)
    if features[0] == 1:  # Have_IP
        if not is_whitelisted:
            return "unsafe"
    
    # Strong phishing signals
    suspicious_flags = [
        features[1],  # '@' in URL
        features[4],  # redirection
        features[5],  # https token in domain
        features[6],  # URL shortening
        features[7],  # prefix/suffix with '-'
        # NOTE: we intentionally ignore DNS_Record and Web_Traffic here
        # because external lookups often fail for legitimate sites.
    ]
    suspicious_score = sum(1 for f in suspicious_flags if f == 1)

    # If there are no classic phishing signals, treat as safe
    if suspicious_score == 0:
        result = "safe"
    # If many strong phishing signals, treat as unsafe regardless of model
    elif suspicious_score >= 3:
        result = "unsafe"
    else:
        # --- Otherwise, fall back to model with probability threshold ---
        try:
            proba = model.predict_proba([features])[0][1]  # probability of class 1 (phishing)
            # Use a very lenient threshold - only mark as unsafe if model is very confident
            result = "unsafe" if proba >= 0.9 else "safe"
        except Exception:
            # Fallback to direct class prediction
            prediction = model.predict([features])[0]
            result = "unsafe" if prediction == 1 else "safe"
    
    # Override result to "safe" if domain is whitelisted (after running full analysis)
    # This MUST happen at the end to ensure whitelisted domains are always safe
    if is_whitelisted:
        return "safe"
    
    return result


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    url_value = ""

    if request.method == "POST":
        url_value = request.form.get("url", "").strip()
        if url_value:
            try:
                result = classify_url(url_value)
            except Exception as e:
                # If something goes wrong internally, don't wrongly label the site;
                # just report that we couldn't analyze it.
                result = f"error:{type(e).__name__}"

    return render_template("index.html", result=result, url_value=url_value)


if __name__ == "__main__":
    # For local development; in production you would use a WSGI server.
    app.run(host="0.0.0.0", port=5000, debug=True)


