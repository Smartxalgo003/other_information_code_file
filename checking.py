import requests
import webbrowser
import datetime

# === CONFIG ===
API_KEY      = "34123f02"
API_SECRET   = "1e5af677-65b8-4041-ac1a-36659c9cb1f5"
DHAN_CLIENT_ID = "1108817615"  
REDIRECT_URL = "http://localhost:3000/callback"  
BASE_URL     = "https://auth.dhan.co"

# === STEP 1: Generate Consent ===
def generate_consent():
    url = f"{BASE_URL}/app/generate-consent?client_id={DHAN_CLIENT_ID}"
    headers = {
        "app_id":     API_KEY,
        "app_secret": API_SECRET
    }
    r = requests.post(url, headers=headers)
    print("STEP 1 response:", r.status_code, r.text)
    r.raise_for_status()
    data = r.json()
    consent_app_id = data.get("consentAppId")
    print(f"[STEP 1] ConsentAppId: {consent_app_id}")
    return consent_app_id

# === STEP 2: User Login (Browser Redirect) ===
def open_login_browser(consent_app_id):
    login_url = f"{BASE_URL}/login/consentApp-login?consentAppId={consent_app_id}"
    print(f"[STEP 2] Opening browser for login: {login_url}")
    webbrowser.open(login_url)
    print("After successful login, you will be redirected to your Redirect URL with a tokenId parameter.")
    token_id = input("Enter the tokenId from redirect URL: ").strip()
    return token_id

# === STEP 3: Consume Consent (Get Access Token) ===
def consume_consent(token_id):
    url = f"{BASE_URL}/app/consumeApp-consent?tokenId={token_id}"
    headers = {
        "app_id":     API_KEY,
        "app_secret": API_SECRET
    }
    r = requests.post(url, headers=headers)  # Use POST as per docs
    print("STEP 3 response:", r.status_code, r.text)
    r.raise_for_status()
    data = r.json()
    access_token = data.get("accessToken")
    expiry_time  = data.get("expiryTime")
    print(f"[STEP 3] Access Token: {access_token}")
    print(f"Token valid till: {datetime(expiry_time)}")
    return data

if __name__ == "__main__":
    print("=== DHANHQ API ACCESS TOKEN GENERATOR ===")
    consent_app_id = generate_consent()
    token_id       = open_login_browser(consent_app_id)
    token_data     = consume_consent(token_id)
    print("\n✅ Done! Access token generated successfully.")




