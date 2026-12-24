"""Generate the small sample lecture PDFs in sample_lectures/ (needs `pip install fpdf2`)."""

from pathlib import Path

from fpdf import FPDF

LECTURES = {
    "week01_intro_to_ml.pdf": [
        (
            "Week 1: What is machine learning?",
            "Machine learning is the study of programs that improve at a task through experience. "
            "Instead of writing rules by hand, we give the program examples and let it find the rules. "
            "In supervised learning every example comes with the correct answer, called a label. "
            "Classification predicts a category, such as spam or not spam. Regression predicts a number, "
            "such as the resale price of a flat.",
        ),
        (
            "Overfitting and generalisation",
            "A model overfits when it memorises the training data, including its noise, and then performs "
            "poorly on new data. We detect overfitting by holding out a validation set the model never trains on. "
            "If training accuracy keeps rising while validation accuracy falls, the model is overfitting. "
            "Common remedies are collecting more data, regularisation, simpler models and early stopping.",
        ),
    ],
    "week02_neural_networks.pdf": [
        (
            "Week 2: Neural networks",
            "A neural network is built from layers of neurons. Each neuron computes a weighted sum of its inputs, "
            "adds a bias, and passes the result through a non-linear activation function such as ReLU. "
            "Without non-linear activations, stacking layers would still only produce a linear model.",
        ),
        (
            "Training with gradient descent",
            "Training means adjusting the weights to reduce a loss function. Gradient descent computes the gradient "
            "of the loss with respect to every weight and takes a small step in the opposite direction. "
            "The size of that step is the learning rate. Too large a learning rate makes training diverge; "
            "too small makes it painfully slow. Backpropagation is the algorithm that computes these gradients "
            "efficiently by applying the chain rule layer by layer, from the output back to the input.",
        ),
    ],
    "week03_retrieval_augmented_generation.pdf": [
        (
            "Week 3: Retrieval-augmented generation (RAG)",
            "Large language models only know what was in their training data. Retrieval-augmented generation gives "
            "the model fresh, private or domain-specific knowledge at question time. The pipeline has four steps: "
            "split documents into chunks, embed each chunk as a vector, retrieve the chunks whose vectors are closest "
            "to the question's vector, and pass those chunks to the model together with the question.",
        ),
        (
            "Design choices in RAG",
            "Chunk size is a trade-off: small chunks are precise but lose context, large chunks keep context but "
            "dilute relevance. An overlap between consecutive chunks stops ideas from being cut in half. "
            "Asking the model to cite which chunk supports each claim makes answers checkable and reduces "
            "hallucination. Evaluate a RAG system on two things separately: did retrieval find the right chunks, "
            "and did the model answer faithfully from them.",
        ),
    ],
}


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "sample_lectures"
    out.mkdir(exist_ok=True)
    for name, pages in LECTURES.items():
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        for title, body in pages:
            pdf.add_page()
            pdf.set_font("Helvetica", "B", 16)
            pdf.multi_cell(0, 10, title)
            pdf.ln(4)
            pdf.set_font("Helvetica", size=12)
            pdf.multi_cell(0, 7, body)
        pdf.output(str(out / name))
        print("wrote", out / name)


if __name__ == "__main__":
    main()
