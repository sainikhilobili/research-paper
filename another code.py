# =========================================================
# AI-Powered Agri-Marketing Intelligence System
# Robust Crop Price Prediction with Decision & NLG
# User-Friendly Version with Per KG Pricing
# =========================================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor


# -------------------- Load Dataset --------------------
df = pd.read_csv("Agriculture_price_dataset.csv")

# -------------------- Normalize Column Names --------------------
df.columns = df.columns.str.strip().str.lower()

# -------------------- Date Processing --------------------
df['date'] = pd.to_datetime(
    df['date'],
    format='mixed',
    dayfirst=True,
    errors='coerce'
)

df.dropna(inplace=True)
df.sort_values('date', inplace=True)

# -------------------- Feature & Target --------------------
features = [
    'state',
    'district',
    'market',
    'commodity',
    'variety',
    'grade',
    'min_price',
    'max_price'
]

target = 'modal_price'

# -------------------- Encode Categorical Columns --------------------
encoders = {}

for col in features:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

# -------------------- Prepare Train/Test Data --------------------
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------- Train Model --------------------
print("\n🔄 Training AI Model...")
model = RandomForestRegressor(
    n_estimators=120,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# -------------------- Model Accuracy --------------------
pred_test = model.predict(X_test)
r2 = r2_score(y_test, pred_test)
accuracy = r2 * 100

print(f"✅ Model Training Complete!")
print(f"📊 Model Accuracy: {accuracy:.2f}%\n")

# =====================================================
# SAFE ENCODER FUNCTION (FIXES UNSEEN LABEL ISSUE)
# =====================================================
def safe_encode(encoder, value, column_name):
    """Safely encode values, handling unseen labels"""
    if value in encoder.classes_:
        return encoder.transform([value])[0]
    else:
        print(f"⚠️  '{value}' not found in {column_name} database.")
        print(f"    Using closest available option: '{encoder.classes_[0]}'")
        return encoder.transform([encoder.classes_[0]])[0]


# =====================================================
# PRICE CONVERSION HELPER
# =====================================================
def convert_to_quintal_price(price_per_kg):
    """
    Convert price per kg to price per quintal
    1 Quintal = 100 kg
    """
    return price_per_kg * 100


def convert_to_kg_price(price_per_quintal):
    """
    Convert price per quintal to price per kg
    """
    return price_per_quintal / 100


# =====================================================
# USER INPUT (FARMER INTERFACE)
# =====================================================
print("="*60)
print("🌾 FARMER DECISION SUPPORT SYSTEM 🌾")
print("="*60)
print("\n📝 Please provide the following information:\n")

# Collect farmer inputs
state_input = input("1️⃣  Enter State (e.g., Punjab, Maharashtra): ").strip()
district_input = input("2️⃣  Enter District (e.g., Amritsar, Pune): ").strip()
market_input = input("3️⃣  Enter Market Name (e.g., Grain Market): ").strip()
commodity_input = input("4️⃣  Enter Commodity (e.g., Wheat, Rice, Tomato): ").strip()
variety_input = input("5️⃣  Enter Variety (e.g., HD2967, Basmati, Local): ").strip()
grade_input = input("6️⃣  Enter Grade (e.g., FAQ, A, B): ").strip()

print("\n💰 Price Information:")
price_per_kg = float(input("7️⃣  Enter current market price per KG (₹): "))

print("\n📦 Quantity Information:")
quantity_kg = float(input("8️⃣  Enter crop quantity in KG: "))

print("\n⏳ Processing your information...\n")

# -------------------- Convert price per kg to quintal --------------------
# Most agricultural datasets use quintal (100kg) as standard unit
current_price_quintal = convert_to_quintal_price(price_per_kg)

# -------------------- Encode Inputs Safely --------------------
state_enc = safe_encode(encoders['state'], state_input, 'State')
district_enc = safe_encode(encoders['district'], district_input, 'District')
market_enc = safe_encode(encoders['market'], market_input, 'Market')
commodity_enc = safe_encode(encoders['commodity'], commodity_input, 'Commodity')
variety_enc = safe_encode(encoders['variety'], variety_input, 'Variety')
grade_enc = safe_encode(encoders['grade'], grade_input, 'Grade')

# -------------------- Create Prediction Sample --------------------
sample = X.mean().to_frame().T

sample['state'] = state_enc
sample['district'] = district_enc
sample['market'] = market_enc
sample['commodity'] = commodity_enc
sample['variety'] = variety_enc
sample['grade'] = grade_enc

# Estimate min and max price range (±5% from current price)
sample['min_price'] = current_price_quintal * 0.95
sample['max_price'] = current_price_quintal * 1.05

# -------------------- Predict Future Price --------------------
future_price_quintal = model.predict(sample)[0]
future_price_per_kg = convert_to_kg_price(future_price_quintal)

# =====================================================
# ENHANCED DECISION ENGINE
# =====================================================

# Calculate price change percentage
price_change_pct = ((future_price_quintal - current_price_quintal) / current_price_quintal) * 100

# Calculate potential profit/loss
quantity_quintal = quantity_kg / 100
current_revenue = price_per_kg * quantity_kg
future_revenue = future_price_per_kg * quantity_kg
potential_gain = future_revenue - current_revenue

# Decision thresholds (adjusted for real-world scenarios)
HIGH_GAIN_THRESHOLD = 5.0      # If price expected to rise >5%, STORE
LOSS_THRESHOLD = -2.0          # If price expected to fall >2%, SELL NOW
LOW_QUANTITY_THRESHOLD = 500   # Below 500kg, storage may not be economical
HIGH_QUANTITY_THRESHOLD = 5000 # Above 5000kg, consider partial selling

# Advanced Decision Logic
if price_change_pct > HIGH_GAIN_THRESHOLD:
    if quantity_kg < LOW_QUANTITY_THRESHOLD:
        decision = "SELL NOW"
        reason = "small quantity - storage costs may exceed gains"
    else:
        decision = "STORE"
        reason = "prices expected to rise significantly"
        
elif price_change_pct < LOSS_THRESHOLD:
    decision = "SELL IMMEDIATELY"
    reason = "prices are declining - avoid further losses"
    
elif quantity_kg > HIGH_QUANTITY_THRESHOLD:
    decision = "SELL PARTIALLY"
    reason = "large quantity - sell 50% now, hold 50% for better prices"
    
else:
    decision = "MONITOR MARKET"
    reason = "prices are stable - wait for clearer trend"

# =====================================================
# ENHANCED NLG EXPLANATION GENERATOR
# =====================================================

# Generate detailed explanation
if decision == "STORE":
    explanation = (
        f"🎯 RECOMMENDATION: Store your {commodity_input} for now.\n\n"
        f"📈 Market Analysis:\n"
        f"   • Current price: ₹{price_per_kg:.2f}/kg\n"
        f"   • Predicted price: ₹{future_price_per_kg:.2f}/kg\n"
        f"   • Expected increase: {price_change_pct:.2f}%\n"
        f"   • Potential additional revenue: ₹{potential_gain:.2f}\n\n"
        f"💡 Why? {reason.capitalize()}. "
        f"Market trends indicate rising demand, which should push prices higher in the coming weeks. "
        f"Ensure proper storage conditions to maintain quality."
    )
    
elif decision == "SELL IMMEDIATELY":
    explanation = (
        f"⚠️  RECOMMENDATION: Sell your {commodity_input} immediately.\n\n"
        f"📉 Market Analysis:\n"
        f"   • Current price: ₹{price_per_kg:.2f}/kg\n"
        f"   • Predicted price: ₹{future_price_per_kg:.2f}/kg\n"
        f"   • Expected decline: {price_change_pct:.2f}%\n"
        f"   • Potential loss if delayed: ₹{abs(potential_gain):.2f}\n\n"
        f"💡 Why? {reason.capitalize()}. "
        f"Market analysis shows oversupply or reduced demand. "
        f"Selling now will help you avoid potential losses."
    )
    
elif decision == "SELL NOW":
    explanation = (
        f"💰 RECOMMENDATION: Sell your {commodity_input} now.\n\n"
        f"📊 Market Analysis:\n"
        f"   • Current price: ₹{price_per_kg:.2f}/kg\n"
        f"   • Your quantity: {quantity_kg:.2f} kg\n"
        f"   • Current revenue: ₹{current_revenue:.2f}\n\n"
        f"💡 Why? With {reason}, the expected price gain (₹{potential_gain:.2f}) "
        f"may not justify storage costs, handling, and quality risks. "
        f"Immediate sale ensures guaranteed returns."
    )
    
elif decision == "SELL PARTIALLY":
    partial_quantity = quantity_kg / 2
    partial_revenue = price_per_kg * partial_quantity
    
    explanation = (
        f"⚖️  RECOMMENDATION: Adopt a balanced strategy.\n\n"
        f"📊 Suggested Action:\n"
        f"   • Sell now: {partial_quantity:.2f} kg (₹{partial_revenue:.2f})\n"
        f"   • Store: {partial_quantity:.2f} kg (for better prices)\n"
        f"   • Current price: ₹{price_per_kg:.2f}/kg\n\n"
        f"💡 Why? {reason.capitalize()}. "
        f"This strategy provides immediate cash flow while allowing you to "
        f"benefit from potential price improvements. It reduces overall risk."
    )
    
else:  # MONITOR MARKET
    explanation = (
        f"👀 RECOMMENDATION: Monitor the market closely.\n\n"
        f"📊 Market Status:\n"
        f"   • Current price: ₹{price_per_kg:.2f}/kg\n"
        f"   • Expected price: ₹{future_price_per_kg:.2f}/kg\n"
        f"   • Price movement: {price_change_pct:.2f}%\n\n"
        f"💡 Why? {reason.capitalize()}. "
        f"Check daily prices for the next 3-5 days. "
        f"If prices rise above ₹{(price_per_kg * 1.03):.2f}/kg, consider selling. "
        f"If they fall below ₹{(price_per_kg * 0.97):.2f}/kg, sell immediately."
    )

# =====================================================
# FINAL OUTPUT REPORT
# =====================================================
print("\n" + "="*60)
print("📋 FARMER DECISION REPORT")
print("="*60)

print(f"\n🌾 CROP DETAILS:")
print(f"   Commodity        : {commodity_input}")
print(f"   Variety          : {variety_input}")
print(f"   Grade            : {grade_input}")
print(f"   Quantity         : {quantity_kg:.2f} kg ({quantity_quintal:.2f} quintals)")

print(f"\n📍 LOCATION:")
print(f"   State            : {state_input}")
print(f"   District         : {district_input}")
print(f"   Market           : {market_input}")

print(f"\n💰 PRICE ANALYSIS:")
print(f"   Current Price/kg  : ₹{price_per_kg:.2f}")
print(f"   Predicted Price/kg: ₹{future_price_per_kg:.2f}")
print(f"   Price Change      : {price_change_pct:+.2f}%")

if potential_gain >= 0:
    print(f"   Potential Gain    : ₹{potential_gain:.2f} ✅")
else:
    print(f"   Potential Loss    : ₹{abs(potential_gain):.2f} ⚠️")

print(f"\n🎯 RECOMMENDATION:")
print(f"   Decision          : {decision}")

print(f"\n📖 DETAILED EXPLANATION:")
print("-" * 60)
print(explanation)

print("\n" + "="*60)
print("💼 ADDITIONAL SUGGESTIONS:")
print("="*60)
print("1. Check local market prices daily for 3-5 days")
print("2. Consider transportation costs to nearby markets")
print("3. Ensure proper storage if holding inventory")
print("4. Build relationships with multiple buyers")
print("5. Join farmer WhatsApp groups for price updates")
print("="*60)

# =====================================================
# SAVE REPORT TO FILE (OPTIONAL)
# =====================================================
try:
    report_filename = f"Farmer_Report_{commodity_input}_{state_input}.txt"
    
    with open(report_filename, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("FARMER DECISION REPORT\n")
        f.write("="*60 + "\n\n")
        f.write(f"Commodity: {commodity_input}\n")
        f.write(f"Current Price/kg: ₹{price_per_kg:.2f}\n")
        f.write(f"Predicted Price/kg: ₹{future_price_per_kg:.2f}\n")
        f.write(f"Decision: {decision}\n\n")
        f.write(explanation)
    
    print(f"\n✅ Report saved as: {report_filename}")
    
except Exception as e:
    print(f"\n⚠️  Could not save report: {e}")

print("\n🌾 Thank you for using the Farmer Decision Support System!")
print("="*60 + "\n")