


import os
import html2text
import argparse
from bs4 import BeautifulSoup

DEFAULT_SOURCE_ENCODING = "utf-8" # "ISO-8859-1" 
# You can add or remove tags here as needed:
BOILERPLATE_TAGS = ["header", "nav", "footer", "aside", "script", "style"]

# ---------- Boilerplate Stripper ----------
def strip_boilerplate(html_text, boilerplate_tags):
    soup = BeautifulSoup(html_text, "html.parser")

    for tag in boilerplate_tags:
        for element in soup.find_all(tag):
            element.decompose()

    main = soup.find("main")
    if main:
        return str(main)
    else:
        return str(soup)

# ---------- HTML → Markdown ----------
def convert_html_to_markdown(html_text):
    converter = html2text.HTML2Text()
    converter.ignore_links = True
    converter.ignore_images = True
    converter.ignore_emphasis = False
    converter.body_width = 0  # Don't wrap lines
    markdown = converter.handle(html_text)
    return markdown.strip()

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser(
        description="Convert HTML files to cleaned Markdown with boilerplate removal."
    )
    parser.add_argument("-s", "--source", type=str, required=True, help="Source directory with HTML files")
    parser.add_argument("-o", "--output", type=str, required=True, help="Output directory for Markdown files")
    parser.add_argument("--encoding", type=str, default=DEFAULT_SOURCE_ENCODING, help="Source HTML file encoding (default: utf-8)")
    parser.add_argument(
        "--boilerplate",
        nargs="*",
        default=BOILERPLATE_TAGS,
        help="HTML tags to remove as boilerplate"
    )

    args = parser.parse_args()

    source_dir = args.source
    output_dir = args.output
    source_encoding = args.encoding
    boilerplate_tags = args.boilerplate

    print(f"🔍 Source Dir: {source_dir}")
    print(f"📤 Output Dir: {output_dir}")
    print(f"🔑 Encoding: {source_encoding}")
    print(f"🧹 Boilerplate Tags: {boilerplate_tags}")

    if not os.path.exists(source_dir):
        print(f"❌ Source directory '{source_dir}' does not exist.")
        return

    os.makedirs(output_dir, exist_ok=True)

    for root, _, files in os.walk(source_dir):
        for filename in files:
            if filename.endswith(".html"):
                html_path = os.path.join(root, filename)
                rel_dir = os.path.relpath(root, source_dir)
                output_subdir = os.path.join(output_dir, rel_dir)
                os.makedirs(output_subdir, exist_ok=True)

                with open(html_path, "r", encoding=source_encoding) as f:
                    html = f.read()

                cleaned_html = strip_boilerplate(html, boilerplate_tags)
                markdown = convert_html_to_markdown(cleaned_html)

                output_filename = os.path.splitext(filename)[0] + ".md"
                output_path = os.path.join(output_subdir, output_filename)

                with open(output_path, "w", encoding="utf-8") as f:
                    f.write(markdown)

                print(f"✅ Cleaned & converted: {html_path} → {output_path}")

    print("All HTML files converted to clean Markdown!")

if __name__ == "__main__":
    main()
