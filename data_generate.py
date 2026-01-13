import random

def generate_sample_data():
    """Generate synthetic review data for testing"""
    print("Generating sample data...")
    
    # Positive templates
    pos_templates = [
        "I love this product! It's amazing and works perfectly.",
        "This is excellent! Highly recommend it to everyone.",
        "Great purchase! The quality is wonderful and I'm very satisfied.",
        "Fantastic product! Great value for money. I love it!",
        "Amazing! This exceeded my expectations. Outstanding quality!"
    ]
    
    # Negative templates
    neg_templates = [
        "I hate this product. It's terrible and doesn't work properly.",
        "This is awful. Would not recommend to anyone.",
        "Bad purchase. The quality is poor and I'm disappointed.",
        "Terrible product. No value for money. I regret it.",
        "Horrible! This failed my expectations. Poor quality."
    ]
    
    pos_words = ['love', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 'perfect']
    neg_words = ['hate', 'terrible', 'awful', 'horrible', 'poor', 'bad', 'disappointing']
    
    # Generate 20000 reviews of each type
    pos_reviews = []
    for i in range(20000):
        review = pos_templates[i % len(pos_templates)]
        review += f" I really enjoy this! {pos_words[i % len(pos_words)].capitalize()} product."
        pos_reviews.append(review)
    
    neg_reviews = []
    for i in range(20000):
        review = neg_templates[i % len(neg_templates)]
        if i % 3 == 0:
            review = "No! " + review
        review += f" I don't recommend this. {neg_words[i % len(neg_words)].capitalize()} quality."
        neg_reviews.append(review)
    
    # Save to files
    with open('positive-reviews.txt', 'w', encoding='utf-8') as f:
        for review in pos_reviews:
            f.write(review + '\n')
    
    with open('negative-reviews.txt', 'w', encoding='utf-8') as f:
        for review in neg_reviews:
            f.write(review + '\n')
    
    # Generate word lists
    pos_word_list = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'fantastic', 
                     'love', 'best', 'perfect', 'awesome', 'beautiful', 'outstanding']
    neg_word_list = ['bad', 'terrible', 'awful', 'horrible', 'worst', 'poor', 
                     'disappointing', 'useless', 'waste', 'hate', 'dislike', 'pathetic']
    
    with open('positive-words.txt', 'w', encoding='utf-8') as f:
        for word in pos_word_list:
            f.write(word + '\n')
    
    with open('negative-words.txt', 'w', encoding='utf-8') as f:
        for word in neg_word_list:
            f.write(word + '\n')
    
    print("Sample data generated successfully!")
    print(f"- positive-reviews.txt: {len(pos_reviews)} reviews")
    print(f"- negative-reviews.txt: {len(neg_reviews)} reviews")

if __name__ == "__main__":
    generate_sample_data()