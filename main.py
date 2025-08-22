import nltk
import heapq
import string

def summarize_legal_document(document, summary_length=5):
    """
    Summarizes a legal document using nltk.

    Args:
        document (str): The legal document to summarize.
        summary_length (int): The desired number of sentences in the summary.

    Returns:
        str: A simplified summary of the legal document.
    """

    # Preprocess the document
    article_text = document.lower()
    article_text = article_text.translate(str.maketrans('', '', string.punctuation))

    # Tokenize the document
    sentence_list = nltk.sent_tokenize(document)
    stopwords = nltk.corpus.stopwords.words('english')

    # Calculate word frequencies
    word_frequencies = {}
    for word in nltk.word_tokenize(article_text):
        if word not in stopwords:
            if word not in word_frequencies.keys():
                word_frequencies[word] = 1
            else:
                word_frequencies[word] += 1

    maximum_frequency = max(word_frequencies.values())

    for word in word_frequencies.keys():
        word_frequencies[word] = (word_frequencies[word]/maximum_frequency)

    # Calculate sentence scores
    sentence_scores = {}
    for sent in sentence_list:
        for word in nltk.word_tokenize(sent.lower()):
            if word in word_frequencies.keys():
                if len(sent.split(' ')) < 30: # Avoid overly long sentences
                    if sent not in sentence_scores.keys():
                        sentence_scores[sent] = word_frequencies[word]
                    else:
                        sentence_scores[sent] += word_frequencies[word]

    # Get the summary
    best_sentences = heapq.nlargest(summary_length, sentence_scores, key=sentence_scores.get)

    summary = ' '.join(best_sentences)
    return summary

if __name__ == '__main__':
    # Example Legal Document (Synthetic)
    legal_document = """
    This is a sample legal document. It outlines the terms and conditions of a hypothetical agreement.
    The agreement is between two parties, Party A and Party B. Party A agrees to provide services to Party B.
    Party B agrees to compensate Party A for these services. The compensation will be $100 per hour.
    This agreement is governed by the laws of the State of Example. Any disputes will be resolved through arbitration.
    The term of this agreement is one year, commencing on January 1, 2024. This document is confidential.
    Unauthorized disclosure of this document is strictly prohibited. Party A and Party B both agree to these terms.
    Failure to comply with these terms will result in legal action. This is a legally binding agreement.
    Please read this document carefully before signing. By signing, you acknowledge that you understand and agree to all terms.
    """

    # Generate the summary
    summary = summarize_legal_document(legal_document)

    # Print the summary
    print("Original Document:\n", legal_document)
    print("\nSummary:\n", summary)