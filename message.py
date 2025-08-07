from flask import Flask, render_template, jsonify
from twilio.rest import Client

app = Flask(__name__)

# Twilio credentials
accountSid = "account_sid = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxx""
authToken = "account_sid = "ACxxxxxxxxxxxxxxxxxxxxxxxxxxxx""
client = Client(accountSid, authToken)

@app.route('/')
def index():
    # Render the HTML page
    return render_template('sos_button.html')

@app.route('/send-sos', methods=['POST'])
def send_sos():
    try:
        # SOS message content
        emergency_message = (
            "**URGENT: Your Daughter is in an Emergency!** 🚨\n\n"
            "Dear Raj,\n\n"
            "Your daughter, Maha, is in an emergency situation in **Coimbatore**. "
            "Please take immediate action.\n\n"
            "🔗 **Access her live camera feed here:**\n"
            "https://f866-2409-40f4-2103-7899-2486-f111-52bc-ad9a.ngrok-free.app/\n\n"
            "📍 **Last known location:** Coimbatore\n\n"
            "📞 Please try to contact her immediately and we will alert authorities."
        )

        # Send SOS message via WhatsApp using Twilio
        message = client.messages.create(
            from_="whatsapp:+14155238886",  # Twilio sandbox number
            body=emergency_message,
            to="whatsapp:+919159850393"  # Replace with the recipient's WhatsApp number
        )

        return jsonify({"message": "SOS Sent!", "sid": message.sid}), 200
    except Exception as e:
        return jsonify({"message": f"Failed to send SOS: {str(e)}"}), 400

if __name__ == '__main__':
    app.run(debug=True)
