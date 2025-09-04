import tkinter as tk
from tkinter import filedialog, messagebox
import fitz  # PyMuPDF
import openai
import tiktoken
import numpy as np
import threading
import os
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from difflib import get_close_matches

# ---- CONFIG ----
EMBED_MODEL = "text-embedding-ada-002"
GPT_MODEL = "gpt-3.5-turbo"  # or "gpt-4" if available
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
TOP_N_CHUNKS = 4
SURROUND_CHARS = 120

openai.api_key ='OPENAIKEY__________'
FONT = ("Helvetica", 12)
BUTTON_FONT = ("Helvetica", 12, "bold")
LABEL_FONT = ("Helvetica", 13, "bold")
BG_COLOR = "#1a1a1a"         
BUTTON_BG = "#ff5722"         
BUTTON_FG = "#ffffff"         
OUTPUT_BG = "#ffffff"         
OUTPUT_FG = "#111111"         
ACCENT_COLOR = "#4caf50"      
WINDOW_SIZE = "1200x700"

class PDFRequirementExtractorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PDF Requirement Extractor")
        self.root.geometry(WINDOW_SIZE)
        self.root.configure(bg=BG_COLOR)
        self.pdf_files = [[] for _ in range(4)]
        self.requirement_texts = [tk.StringVar() for _ in range(4)]
        self.status_var = tk.StringVar()
        self._build_gui()

    def _build_gui(self):
        upload_frame = tk.Frame(self.root, bg=BG_COLOR)
        upload_frame.pack(pady=20, fill="x")

        pdf_titles = [
            "PDF 1\n",
            "PDF 2\n",
            "PDF 3\n",
            "PDF 4\n"
        ]
        self.file_labels = []
        self.requirement_boxes = []
        for i, label in enumerate(pdf_titles):
            col = tk.Frame(upload_frame, bg=BG_COLOR)
            col.pack(side="left", expand=True, fill="y", padx=10)
            title = tk.Label(col, text=label, font=LABEL_FONT, bg=BG_COLOR, fg=ACCENT_COLOR, justify="center")
            title.pack(pady=(0, 5))
            file_btn = tk.Button(col, text="Select PDF(s)", font=BUTTON_FONT, bg=BUTTON_BG, fg=BUTTON_FG,
                                 command=lambda idx=i: self._select_pdfs(idx))
            file_btn.pack(pady=(0, 5), fill="x")
            file_label = tk.Label(col, text="No file selected", font=FONT, bg=BG_COLOR, fg="#444", wraplength=180, justify="left")
            file_label.pack(pady=(0, 10), fill="x")
            self.file_labels.append(file_label)
            req_label = tk.Label(col, text="Requirements (one per line):", font=FONT, bg=BG_COLOR)
            req_label.pack()
            req_box = tk.Text(col, height=10, width=28, font=FONT, bg=OUTPUT_BG, fg=OUTPUT_FG, wrap="word")
            req_box.pack(pady=(0, 10), fill="x")
            self.requirement_boxes.append(req_box)

        process_btn = tk.Button(self.root, text="Process All", font=BUTTON_FONT, bg=BUTTON_BG, fg=BUTTON_FG, command=self._process_all)
        process_btn.pack(pady=(10, 0))

        fill_checklist_btn = tk.Button(self.root, text="Fill Checklist from Completed Excel", font=BUTTON_FONT, bg=BUTTON_BG, fg=BUTTON_FG, command=self._fill_checklist_from_completed)
        fill_checklist_btn.pack(pady=(10, 0))

        status_label = tk.Label(self.root, textvariable=self.status_var, font=FONT, bg=BG_COLOR, fg="#444")
        status_label.pack(pady=(10, 0))

    def _select_pdfs(self, idx):
        files = filedialog.askopenfilenames(title="Select PDF files", filetypes=[("PDF Files", "*.pdf")])
        if files:
            self.pdf_files[idx] = list(files)
            self.file_labels[idx].config(text="\n".join([os.path.basename(f) for f in files]))
        else:
            self.pdf_files[idx] = []
            self.file_labels[idx].config(text="No file selected")

    def _process_all(self):
        thread = threading.Thread(target=self._process_all_thread)
        thread.start()

    def _process_all_thread(self):
        self.status_var.set("Processing PDFs and requirements...")
        self.root.update_idletasks()
        for idx in range(4):
            pdfs = self.pdf_files[idx]
            reqs = self.requirement_boxes[idx].get("1.0", "end").strip().splitlines()
            reqs = [r.strip() for r in reqs if r.strip()]
            if not pdfs or not reqs:
                continue
            try:
                results = self._process_pdfs_and_requirements(pdfs, reqs)
                self._save_results_excel(results, idx)
            except Exception as e:
                messagebox.showerror("Error", f"Error processing set {idx+1}: {e}")
        self.status_var.set("Done! Each set's results saved as Excel.")

    def _process_pdfs_and_requirements(self, pdf_paths, requirements):
        SIMILARITY_THRESHOLD = 0.5  # Stricter threshold for fallback
        # 1. Extract and chunk all PDFs
        all_chunks = []
        chunk_sources = []
        for pdf_path in pdf_paths:
            doc = fitz.open(pdf_path)
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                if not text.strip():
                    continue
                # Chunk by words
                words = text.split()
                for i in range(0, len(words), CHUNK_SIZE - CHUNK_OVERLAP):
                    chunk = " ".join(words[i:i+CHUNK_SIZE])
                    all_chunks.append(chunk)
                    chunk_sources.append((os.path.basename(pdf_path), page_num+1, chunk))
        if not all_chunks:
            raise Exception("No text found in selected PDFs.")

        # 2. Get embeddings for all chunks
        embeddings = []
        for i in range(0, len(all_chunks), 100):
            batch = all_chunks[i:i+100]
            resp = openai.Embedding.create(input=batch, model=EMBED_MODEL)
            for emb in resp['data']:
                embeddings.append(np.array(emb['embedding']))
        embeddings = np.stack(embeddings)

        # 3. For each requirement, get embedding, find top-N similar chunks, send to GPT
        results = []
        for req in requirements:
            req_emb = openai.Embedding.create(input=[req], model=EMBED_MODEL)['data'][0]['embedding']
            req_emb = np.array(req_emb)
            sims = embeddings @ req_emb / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(req_emb) + 1e-8)
            top_idx = np.argsort(sims)[-TOP_N_CHUNKS:][::-1]
            best_sim = sims[top_idx[0]]
            fallback_pdf_file, fallback_page_num, fallback_chunk = chunk_sources[top_idx[0]]
            fallback_extract = fallback_chunk[:SURROUND_CHARS] + "..." if len(fallback_chunk) > SURROUND_CHARS else fallback_chunk

            context = ""
            for idx2 in top_idx:
                pdf_file, page_num, chunk = chunk_sources[idx2]
                context += f"---\nPDF: {pdf_file}\nPage: {page_num}\nText:\n{chunk}\n"
            gpt_prompt = (
                f"You are a construction document assistant. Given the following document excerpts, extract the value for the requirement below.\n"
                f"Requirement: {req}\n"
                f"Instructions:\n"
                f"- If you find a clear answer, return it as 'Found Value'.\n"
                f"- Also return the PDF file name, page number, and a short extract as evidence.\n"
                f"- If not found, return 'Not Found'.\n"
                f"Format your answer as:\n"
                f"Found Value: <value>\nPDF File: <file>\nPage: <page>\nExtract: <evidence>\n"
                f"---\n"
                f"{context}"
            )
            try:
                response = openai.ChatCompletion.create(
                    model=GPT_MODEL,
                    messages=[{"role": "user", "content": gpt_prompt}],
                    max_tokens=2048,
                    temperature=0
                )
                answer = response['choices'][0]['message']['content']
            except Exception as e:
                answer = f"Found Value: Not Found\nPDF File: -\nPage: -\nExtract: -"
            # Parse answer
            found_value = "-"
            pdf_file = "-"
            page = "-"
            extract = "-"
            for line in answer.splitlines():
                if line.lower().startswith("found value:"):
                    found_value = line.split(":", 1)[1].strip()
                elif line.lower().startswith("pdf file:"):
                    pdf_file = line.split(":", 1)[1].strip()
                elif line.lower().startswith("page:"):
                    page = line.split(":", 1)[1].strip()
                elif line.lower().startswith("extract:"):
                    extract = line.split(":", 1)[1].strip()
            # Fallback: if value is Not Found, only use fallback info if similarity is high and keyword is present
            if found_value.lower() == "not found":
                req_keyword = req.split(":")[0].strip().lower()
                if best_sim > SIMILARITY_THRESHOLD and req_keyword in fallback_chunk.lower():
                    pdf_file = fallback_pdf_file
                    page = fallback_page_num
                    extract = fallback_extract
                else:
                    pdf_file = "-"
                    page = "-"
                    extract = "No relevant info found"
            results.append({
                "Requirement": req,
                "Found Value": found_value,
                "PDF File": pdf_file,
                "Page": page,
                "Extract": extract,
                "Similarity": round(float(best_sim), 3)  # Optional: for debugging
            })
        return results

    def _save_results_excel(self, results, idx):
        df = pd.DataFrame(results)
        save_path = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            filetypes=[("Excel files", "*.xlsx")],
            title=f"Save results for Set {idx+1} as..."
        )
        if not save_path:
            return
        df.to_excel(save_path, index=False)
        # Color Found Value cells
        wb = load_workbook(save_path)
        ws = wb.active
        green = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
        red = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
        for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
            cell = row[0]
            if cell.value and str(cell.value).strip().lower() != "not found":
                cell.fill = green
            else:
                cell.fill = red
        wb.save(save_path)

    def _fill_checklist_from_completed(self):
        try:
            completed_path = filedialog.askopenfilename(title="Select completed Excel file", filetypes=[("Excel files", "*.xlsx *.xls")])
            if not completed_path:
                return
            checklist_path = filedialog.askopenfilename(title="Select empty checklist Excel file", filetypes=[("Excel files", "*.xlsx *.xls")])
            if not checklist_path:
                return

            completed_df = pd.read_excel(completed_path)
            if 'Requirement' not in completed_df.columns or 'Found Value' not in completed_df.columns:
                messagebox.showerror("Error", "Completed file must have 'Requirement' and 'Found Value' columns.")
                return

            checklist_df = pd.read_excel(checklist_path)
            if checklist_df.shape[1] < 2:
                messagebox.showerror("Error", "Checklist must have at least two columns (Requirement, Value).")
                return

            # Open the original checklist with openpyxl
            wb = load_workbook(checklist_path)
            ws = wb.active

            # Prepare for fuzzy matching
            completed_short = [str(r).split(":")[0].strip().lower() for r in completed_df['Requirement']]
            for idx, row in checklist_df.iterrows():
                req = str(row[0]).strip()
                cell_value = row[1] if checklist_df.shape[1] > 1 else ""
                if pd.isna(cell_value) or str(cell_value).strip() == "":
                    req_short = req.split(":")[0].strip().lower()
                    matches = get_close_matches(req_short, completed_short, n=1, cutoff=0.5)
                    if matches:
                        match_idx = completed_short.index(matches[0])
                        found_value = completed_df.iloc[match_idx]['Found Value']
                        if str(found_value).strip().lower() != "not found":
                            ws.cell(row=idx+2, column=2).value = found_value

            save_path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")], title="Save filled checklist as...")
            if not save_path:
                return
            wb.save(save_path)
            messagebox.showinfo("Success", f"Checklist filled and saved to {save_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Could not fill checklist: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = PDFRequirementExtractorApp(root)
    root.mainloop()
