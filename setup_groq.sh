#!/bin/bash
# Setup script for Groq API environment

echo "🔑 Groq API Setup"
echo "=================="
echo ""
echo "Please provide your Groq API key:"
echo "(You can get it from: https://console.groq.com/keys)"
echo ""

# Read API key securely
read -s -p "Enter your Groq API key: " GROQ_API_KEY
echo ""

# Export to environment
export GROQ_API_KEY="$GROQ_API_KEY"

# Verify the key works
echo "Verifying API key..."
python3 -c "
import os
from groq import Groq

api_key = os.getenv('GROQ_API_KEY')
if not api_key:
    print('❌ API key not set')
    exit(1)

client = Groq(api_key=api_key)
try:
    response = client.chat.completions.create(
        model='mixtral-8x7b-32768',
        messages=[{'role': 'user', 'content': 'Hello'}],
        max_tokens=10
    )
    print('✅ API key verified successfully!')
except Exception as e:
    print(f'❌ API key verification failed: {e}')
    exit(1)
"

if [ $? -eq 0 ]; then
    echo ""
    echo "🎉 Setup complete! You can now run:"
    echo "export GROQ_API_KEY=\"$GROQ_API_KEY\""
    echo "python3 src/groq_verification.py"
else
    echo ""
    echo "❌ Setup failed. Please check your API key and try again."
fi