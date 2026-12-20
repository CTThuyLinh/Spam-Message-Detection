from transformer_model import SpamPredictor

p = SpamPredictor("models/Transformer/best_transformer_model.pth")
for msg in [
    "WINNER!! You have won a 1000 prize. Call 09061701461 now",
    "Hey, are we still meeting for lunch tomorrow?",
    "Free entry in 2 a wkly comp to win FA Cup final tkts. Text FA to 87121",
    "Ok I will call you after the class",
]:
    print(p.predict(msg), "|", msg)
