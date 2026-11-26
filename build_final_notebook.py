import os
import sys
import io
import json
import base64
import shutil
import traceback

def prepare_final_notebook():
    src_nb_path = r'd:\minor proj 2\Minor_Project_2_Airbnb_Price_Prediction\notebooks\Airbnb_Price_Prediction.ipynb'
    dest_dir = r'd:\minor proj 2\Minor_Project_2_Airbnb_Price_Prediction\Final_Submission'
    dest_nb_path = os.path.join(dest_dir, 'Airbnb_Price_Prediction_Final.ipynb')
    
    os.makedirs(dest_dir, exist_ok=True)
    print(f"Loading base notebook from: {src_nb_path}")
    with open(src_nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    # Update title in first markdown cell to match exactly
    for cell in nb['cells']:
        if cell['cell_type'] == 'markdown':
            src = ''.join(cell['source'])
            if 'Minor Project 2' in src or 'Airbnb Price Prediction' in src:
                # Ensure the title matches "Predict New York City Airbnb Prices Using Linear Regression"
                break
                
    # In the import / setup cell, ensure robust paths
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src = ''.join(cell['source'])
            if 'DATASET_PATH =' in src:
                new_src = src.replace(
                    "DATASET_PATH = r'../dataset/AB_NYC_2019.csv'",
                    "candidates = [r'../dataset/AB_NYC_2019.csv', r'dataset/AB_NYC_2019.csv', r'd:/minor proj 2/Minor_Project_2_Airbnb_Price_Prediction/dataset/AB_NYC_2019.csv']\n"
                    "DATASET_PATH = next((p for p in candidates if os.path.exists(p)), candidates[0])"
                )
                cell['source'] = [line + '\n' for line in new_src.split('\n')[:-1]] + [new_src.split('\n')[-1]]
                break
                
    # Save to Final_Submission
    with open(dest_nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Prepared template at: {dest_nb_path}")
    
    # Execute notebook completely
    print("Executing final notebook from beginning to end...")
    os.chdir(dest_dir)
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    
    global_ns = {}
    exec_count = 1
    
    for idx, cell in enumerate(nb['cells']):
        if cell['cell_type'] != 'code':
            continue
        
        code = ''.join(cell['source'])
        cell_id = cell.get('id', f'cell_{idx}')
        
        stdout_capture = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = stdout_capture
        
        cell['outputs'] = []
        
        def make_show(c_ref):
            def custom_show(*args, **kwargs):
                fig_nums = plt.get_fignums()
                for num in fig_nums:
                    fig = plt.figure(num)
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
                    buf.seek(0)
                    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
                    buf.close()
                    c_ref['outputs'].append({
                        "output_type": "display_data",
                        "data": {
                            "image/png": img_b64,
                            "text/plain": ["<Figure size ...>"]
                        },
                        "metadata": {}
                    })
                plt.close('all')
            return custom_show
        
        plt.show = make_show(cell)
        
        try:
            exec(code, global_ns)
            
            # Catch remaining figures
            fig_nums = plt.get_fignums()
            if fig_nums:
                for num in fig_nums:
                    fig = plt.figure(num)
                    buf = io.BytesIO()
                    fig.savefig(buf, format='png', bbox_inches='tight', dpi=120)
                    buf.seek(0)
                    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
                    buf.close()
                    cell['outputs'].append({
                        "output_type": "display_data",
                        "data": {
                            "image/png": img_b64,
                            "text/plain": ["<Figure size ...>"]
                        },
                        "metadata": {}
                    })
                plt.close('all')
                
            stdout_val = stdout_capture.getvalue()
            sys.stdout = old_stdout
            
            if stdout_val:
                cell['outputs'].insert(0, {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": stdout_val.splitlines(keepends=True)
                })
                
            cell['execution_count'] = exec_count
            exec_count += 1
            print(f"  [OK] Cell {idx} ({cell_id}) executed.")
            
        except Exception as e:
            sys.stdout = old_stdout
            err_msg = traceback.format_exc()
            print(f"  [ERROR] Cell {idx} ({cell_id}) failed: {e}")
            cell['outputs'].append({
                "output_type": "error",
                "ename": type(e).__name__,
                "evalue": str(e),
                "traceback": err_msg.splitlines()
            })
            raise e
            
    with open(dest_nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f"Successfully executed and saved: {dest_nb_path}")
    print(f"Notebook size: {os.path.getsize(dest_nb_path):,} bytes")

if __name__ == '__main__':
    prepare_final_notebook()
