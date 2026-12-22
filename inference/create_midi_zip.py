import os
import shutil
from datetime import datetime

def collect_and_zip_midis(source_folder_path):
    
    source_path = os.path.abspath(source_folder_path).rstrip(os.sep)
    
    if not os.path.exists(source_path):
        print(f"❌ 错误：找不到路径 '{source_path}'")
        return

    current_folder_name = os.path.basename(source_path)
    parent_folder_name = os.path.basename(os.path.dirname(source_path))
    
    if current_folder_name in ['song_predict', 'midi', 'output', 'results']:
        experiment_name = parent_folder_name
    else:
        experiment_name = f"{parent_folder_name}_{current_folder_name}"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    
    target_folder_name = f"{experiment_name}_Midi_{timestamp}"
    
    target_parent_dir = os.path.dirname(source_path)
    target_path = os.path.join(target_parent_dir, target_folder_name)

    if not os.path.exists(target_path):
        os.makedirs(target_path)
        print(f"📂 目标文件夹名已生成: {target_folder_name}")

    midi_count = 0
    print(f"🚀 正在扫描: {source_path}")

    for root, dirs, files in os.walk(source_path):
        if target_path in root:
            continue
            
        for file in files:
            if file.lower().endswith(('.mid', '.midi')):
                source_file = os.path.join(root, file)
                
                target_file = os.path.join(target_path, file)
                if os.path.exists(target_file):
                    sub_folder = os.path.basename(root)
                    if sub_folder != current_folder_name:
                        new_filename = f"{sub_folder}_{file}"
                    else:
                        new_filename = f"copy_{file}"
                    target_file = os.path.join(target_path, new_filename)
                
                try:
                    shutil.copy2(source_file, target_file)
                    midi_count += 1
                except Exception as e:
                    print(f"⚠️ 复制失败: {file} - {e}")

    print(f"✅ 提取完成: 共 {midi_count} 个 MIDI 文件。")

    if midi_count == 0:
        print("⚠️ 未找到任何 MIDI 文件，取消压缩。")
        os.rmdir(target_path)
        return

    print("📦 正在压缩...")
    zip_output_path = target_path
    
    try:
        shutil.make_archive(base_name=zip_output_path, format='zip', root_dir=target_path)
        print(f"\n🎉 成功！压缩包路径如下：")
        print(f"👉 {zip_output_path}.zip")
    except Exception as e:
        print(f"❌ 压缩失败: {e}")

    # shutil.rmtree(target_path)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect MIDI files into a ZIP archive.")
    parser.add_argument("input_folder", help="Directory containing generated MIDI files")
    collect_and_zip_midis(parser.parse_args().input_folder)
