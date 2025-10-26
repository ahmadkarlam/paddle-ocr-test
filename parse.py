# Initialize PaddleOCR instance
from paddleocr import PaddleOCR
import sys

if len(sys.argv) == 1:
    print("No arguments provided")
    exit

filename = sys.argv[1]
output = sys.argv[2]

ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False)

# Run OCR inference on a sample image
result = ocr.predict(
    input=filename)

# Visualize the results and save the JSON results
for res in result:
    res.print()
    res.save_to_img(output)
    res.save_to_json(output)
