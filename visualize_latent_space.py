#!/usr/bin/env python3
"""
Latent Space Visualization for Displacement Field Encoder

This script visualizes the latent space embeddings (PCA/t-SNE) 
computed from displacement field encodings.

Usage:
    python visualize_latent_space.py
    python visualize_latent_space.py --csv-path outputs/latent_vectors/latent_space_embeddings_disp_encoder.csv
"""

import os
import argparse
import base64
import numpy as np
import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html, Input, Output, no_update
from pathlib import Path

# --- 명령줄 인자 파싱 ---
parser = argparse.ArgumentParser(description="Visualize latent space embeddings for displacement field encoder")
parser.add_argument(
    '--csv-path',
    type=str,
    default=None,
    help='Direct path to CSV file. If not specified, uses default file.'
)
parser.add_argument(
    '--output-dir',
    type=str,
    default='outputs/latent_vectors',
    help='Directory containing CSV files (default: outputs/latent_vectors)'
)
parser.add_argument(
    '--port',
    type=int,
    default=8050,
    help='Port to run the Dash server on (default: 8050)'
)
args = parser.parse_args()

# --- CSV 파일 경로 결정 ---
if args.csv_path:
    csv_path = Path(args.csv_path)
else:
    # 기본 파일
    output_dir = Path(args.output_dir)
    csv_path = output_dir / "latent_space_embeddings_disp_encoder.csv"

if not csv_path.exists():
    print(f"✗ Error: CSV file not found: {csv_path}")
    print(f"  Available files in {output_dir}:")
    if output_dir.exists():
        for f in sorted(output_dir.glob("*.csv")):
            print(f"    - {f.name}")
    print("\n💡 Tip: Run the inference_encoder.ipynb notebook (Cell 40) to generate the CSV file.")
    exit(1)

# --- 데이터 로드 ---
print("\n" + "="*60)
print("📂 CSV 파일 정보")
print("="*60)
print(f"📄 사용 중인 CSV 파일: {csv_path.name}")
print(f"📁 절대 경로: {csv_path.resolve()}")
print("="*60 + "\n")

df_embed = pd.read_csv(csv_path)
print(f"✓ 데이터 로드 완료: {len(df_embed)} 행")

# 컬럼 정보 출력
print(f"\n📊 CSV 컬럼: {list(df_embed.columns)}")
required_cols = ['case', 'pc1', 'pc2', 'tsne1', 'tsne2', 'hospital', 'image_path']
missing_cols = [col for col in required_cols if col not in df_embed.columns]
if missing_cols:
    print(f"⚠️  Warning: Missing required columns: {missing_cols}")
    print("   Please check your CSV file format.")
else:
    print("✓ All required columns found")

if 'voxsizes' in df_embed.columns:
    print(f"✓ voxsizes 컬럼 발견: {df_embed['voxsizes'].notna().sum()} / {len(df_embed)} 행에 데이터 있음")
if 'modalities' in df_embed.columns:
    unique_modalities = df_embed['modalities'].unique()
    print(f"✓ modalities: {', '.join(map(str, unique_modalities))}")
if 'hospital' in df_embed.columns:
    unique_hospitals = df_embed['hospital'].unique()
    print(f"✓ hospitals: {', '.join(map(str, unique_hospitals))}")
print()

ID_COL = "case"
IMG_COL = "image_path"

# 이미지 base64 인코딩 (없으면 빈 문자열)
def encode_b64(p):
    if pd.isna(p) or not os.path.exists(p):
        return ""
    try:
        with open(p, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")
    except Exception as e:
        print(f"⚠️  Error encoding {p}: {e}")
        return ""

print("Encoding images to base64...")
df_embed["img_b64"] = df_embed[IMG_COL].apply(encode_b64)
print(f"✓ Encoded {(df_embed['img_b64'] != '').sum()} images")

# phi_plots 경로로 변환하여 추가 이미지 인코딩
def get_phi_plots_path(p):
    """
    Convert original plot path to phi_plots path.
    Example: plots/orig/KMD-12345-1_MRI.png -> phi_plots/KMD-12345-1_phi_0.png
    """
    if pd.isna(p):
        return ""
    path_str = str(p)
    path_obj = Path(path_str)
    
    # 경로에서 'plots/orig'를 'phi_plots'로 변경
    parts = list(path_obj.parts)
    
    # 'plots' 찾기
    if 'plots' in parts:
        plots_idx = parts.index('plots')
        # 'plots/orig' → 'phi_plots'
        new_parts = parts[:plots_idx] + ['phi_plots']
        if plots_idx + 1 < len(parts) and parts[plots_idx + 1] == 'orig':
            # 'orig' 스킵
            new_parts.extend(parts[plots_idx + 2:])
        else:
            new_parts.extend(parts[plots_idx + 1:])
    else:
        return ""
    
    # 파일명에서 '_MRI.png' → '_phi_0.png', '_CT.png' → '_phi_0.png'
    filename = new_parts[-1]
    for modality in ['_MRI.png', '_CT.png', '_T1.png']:
        if filename.endswith(modality):
            filename = filename.replace(modality, '_phi_0.png')
            break
    new_parts[-1] = filename
    
    phi_path = Path(*new_parts)
    # 존재하는지 확인
    if phi_path.exists():
        return str(phi_path)
    return ""

df_embed["phi_image_path"] = df_embed[IMG_COL].apply(get_phi_plots_path)
df_embed["phi_img_b64"] = df_embed["phi_image_path"].apply(encode_b64)
valid_phi = (df_embed['phi_img_b64'] != '').sum()
print(f"✓ Encoded {valid_phi} phi_plots images")
if valid_phi == 0:
    print("  ℹ️  No phi_plots found. Only original plots will be shown.")

# 필터링된 데이터 준비 (이미지가 있는 것만)
df_plot = df_embed[df_embed["img_b64"] != ""].copy()
print(f"\n✓ Total points to visualize: {len(df_plot)}")

if len(df_plot) == 0:
    print("✗ Error: No valid data points with images found.")
    print("  Please check that the image paths in the CSV file are correct.")
    exit(1)

# customdata를 DataFrame에 추가
df_plot['hover_case'] = df_plot[ID_COL]
df_plot['hover_img_b64'] = df_plot["img_b64"]
df_plot['hover_path'] = df_plot[IMG_COL]
df_plot['hover_phi_img_b64'] = df_plot["phi_img_b64"]
df_plot['hover_phi_path'] = df_plot["phi_image_path"]

# metadata 정보도 customdata에 추가 (있는 경우)
df_plot['hover_hospital'] = df_plot.get('hospital', 'N/A')
df_plot['hover_modalities'] = df_plot.get('modalities', 'N/A')
df_plot['hover_shapes'] = df_plot.get('shapes', 'N/A')
df_plot['hover_voxsizes'] = df_plot.get('voxsizes', 'N/A')

# --- PCA 산점도 ---
title_pca = "PCA Latent Space by Hospital (hover to preview plot)"

fig_pca = px.scatter(
    df_plot,
    x="pc1", y="pc2",
    color="hospital",  # 병원별 색상 구분
    hover_name=ID_COL,
    hover_data={
        "pc1": ":.3f", 
        "pc2": ":.3f", 
        "hospital": True,
        "modalities": True if 'modalities' in df_plot.columns else False,
        "voxsizes": ":.3f" if 'voxsizes' in df_plot.columns else False
    },
    custom_data=['hover_case', 'hover_img_b64', 'hover_path', 'hover_phi_img_b64', 'hover_phi_path',
                 'hover_hospital', 'hover_modalities', 'hover_shapes', 'hover_voxsizes'],
    title=title_pca,
    labels={"pc1": "PC1", "pc2": "PC2", "hospital": "Hospital"},
    color_discrete_sequence=px.colors.qualitative.Set2
)
fig_pca.update_traces(
    marker=dict(size=10, opacity=0.7, line=dict(width=1, color='white'))
)

# --- t-SNE 산점도 ---
title_tsne = "t-SNE Latent Space by Hospital (hover to preview plot)"

fig_tsne = px.scatter(
    df_plot,
    x="tsne1", y="tsne2",
    color="hospital",  # 병원별 색상 구분
    hover_name=ID_COL,
    hover_data={
        "tsne1": ":.3f", 
        "tsne2": ":.3f", 
        "hospital": True,
        "modalities": True if 'modalities' in df_plot.columns else False,
        "voxsizes": ":.3f" if 'voxsizes' in df_plot.columns else False
    },
    custom_data=['hover_case', 'hover_img_b64', 'hover_path', 'hover_phi_img_b64', 'hover_phi_path',
                 'hover_hospital', 'hover_modalities', 'hover_shapes', 'hover_voxsizes'],
    title=title_tsne,
    labels={"tsne1": "t-SNE Dim 1", "tsne2": "t-SNE Dim 2", "hospital": "Hospital"},
    color_discrete_sequence=px.colors.qualitative.Set2
)
fig_tsne.update_traces(
    marker=dict(size=10, opacity=0.7, line=dict(width=1, color='white'))
)

# --- Dash 앱 ---
app = Dash(__name__)
app.title = "Displacement Encoder - Latent Space Explorer"

app.layout = html.Div(
    style={
        "fontFamily": "Arial, sans-serif",
        "padding": "20px",
        "backgroundColor": "#f5f5f5"
    },
    children=[
        html.H1("🧠 Displacement Encoder - Latent Space Explorer", 
                style={"textAlign": "center", "color": "#333", "marginBottom": "10px"}),
        html.P(
            f"Visualizing {len(df_plot)} displacement field encodings",
            style={"textAlign": "center", "color": "#666", "marginBottom": "30px", "fontSize": "14px"}
        ),
        
        # 탭으로 PCA/t-SNE 전환
        dcc.Tabs(
            id="tabs",
            value="pca",
            children=[
                dcc.Tab(label="📊 PCA", value="pca"),
                dcc.Tab(label="📈 t-SNE", value="tsne"),
            ],
            style={"marginBottom": "20px"}
        ),
        
        html.Div(
            style={"display": "flex", "gap": "30px", "justifyContent": "flex-start", "maxWidth": "2400px", "margin": "0 auto"},
            children=[
                # 산점도
                html.Div(
                    style={"width": "900px", "flexShrink": "0"},
                    children=[
                        dcc.Graph(
                            id="scatter",
                            figure=fig_pca,
                            style={"height": "700px", "backgroundColor": "white", 
                                   "borderRadius": "10px", "boxShadow": "0 2px 8px rgba(0,0,0,0.1)"}
                        )
                    ]
                ),
                
                # 이미지 프리뷰
                html.Div(
                    style={
                        "width": "1100px",
                        "backgroundColor": "white",
                        "padding": "20px",
                        "borderRadius": "10px",
                        "boxShadow": "0 2px 8px rgba(0,0,0,0.1)"
                    },
                    children=[
                        html.H3("📊 Plot Preview", 
                                style={"marginTop": "0", "color": "#555"}),
                        # 이미지 두 개를 위아래로 배치
                        html.Div(
                            style={"display": "flex", "flexDirection": "column", "gap": "15px", "marginBottom": "15px"},
                            children=[
                                html.Div(
                                    id="original-plot-container",
                                    children=[
                                        html.H4("Original Plot", 
                                                style={"marginTop": "0", "marginBottom": "10px", "color": "#666", "fontSize": "14px"}),
                                        html.Img(
                                            id="preview-img",
                                            style={
                                                "width": "100%",
                                                "height": "400px",
                                                "objectFit": "contain",
                                                "border": "2px solid #e0e0e0",
                                                "borderRadius": "8px",
                                                "backgroundColor": "#fafafa"
                                            }
                                        )
                                    ]
                                ),
                                html.Div(
                                    id="phi-plot-container",
                                    style={"display": "block" if valid_phi > 0 else "none"},
                                    children=[
                                        html.H4("Displacement Field (Phi) Plot", 
                                                style={"marginTop": "0", "marginBottom": "10px", "color": "#666", "fontSize": "14px"}),
                                        html.Img(
                                            id="preview-phi-img",
                                            style={
                                                "width": "100%",
                                                "height": "400px",
                                                "objectFit": "contain",
                                                "border": "2px solid #e0e0e0",
                                                "borderRadius": "8px",
                                                "backgroundColor": "#fafafa"
                                            }
                                        )
                                    ]
                                )
                            ]
                        ),
                        html.Div(
                            id="preview-info",
                            style={
                                "paddingTop": "15px",
                                "fontFamily": "monospace",
                                "fontSize": "14px",
                                "color": "#666",
                                "lineHeight": "1.6"
                            }
                        )
                    ]
                )
            ]
        )
    ]
)

@app.callback(
    Output("scatter", "figure"),
    Input("tabs", "value")
)
def update_scatter(tab):
    """Switch between PCA and t-SNE plots"""
    if tab == "tsne":
        return fig_tsne
    return fig_pca

@app.callback(
    Output("preview-img", "src"),
    Output("preview-phi-img", "src"),
    Output("preview-info", "children"),
    Input("scatter", "hoverData")
)
def on_hover(hoverData):
    """Update preview images and info when hovering over a point"""
    if not hoverData:
        return no_update, no_update, html.Div([
            html.P("👆 Hover over a point to see its plot", 
                   style={"fontStyle": "italic", "color": "#999"})
        ])
    
    # 첫 번째 포인트 정보 추출
    pt = hoverData["points"][0]
    cd = pt.get("customdata", ["", "", "", "", "", "", "", "", ""])
    case = cd[0] if len(cd) > 0 else ""
    img_b64 = cd[1] if len(cd) > 1 else ""
    path = cd[2] if len(cd) > 2 else ""
    phi_img_b64 = cd[3] if len(cd) > 3 else ""
    phi_path = cd[4] if len(cd) > 4 else ""
    hospital_code = cd[5] if len(cd) > 5 else "N/A"
    modalities = cd[6] if len(cd) > 6 else "N/A"
    shapes = cd[7] if len(cd) > 7 else "N/A"
    voxsizes = cd[8] if len(cd) > 8 else "N/A"
    
    # 좌표 정보
    x_val = pt.get("x", 0)
    y_val = pt.get("y", 0)
    
    info_items = [
        html.P([html.Strong("Case ID: "), case], style={"marginBottom": "5px"}),
        html.P([html.Strong("Hospital: "), str(hospital_code)], style={"marginBottom": "5px"}),
    ]
    
    # Metadata 정보 추가
    if modalities != "N/A" and pd.notna(modalities):
        info_items.append(
            html.P([html.Strong("Modality: "), str(modalities)], style={"marginBottom": "5px"})
        )
    if voxsizes != "N/A" and pd.notna(voxsizes):
        # voxsizes를 숫자로 변환 시도
        try:
            vox_val = float(voxsizes)
            voxsize_str = f"{vox_val:.3f} mm"
        except:
            voxsize_str = str(voxsizes)
        info_items.append(
            html.P([html.Strong("Voxel Z-spacing: "), voxsize_str], 
                   style={"marginBottom": "5px"})
        )
    
    info_items.extend([
        html.P([html.Strong("Coordinates: "), f"({x_val:.3f}, {y_val:.3f})"], 
               style={"marginBottom": "5px"}),
        html.Hr(style={"margin": "10px 0", "border": "none", "borderTop": "1px solid #ddd"}),
        html.P([html.Strong("Original Path: ")], style={"marginBottom": "3px"}),
        html.P([html.Code(path, style={"fontSize": "10px", "wordBreak": "break-all"})],
               style={"marginBottom": "8px", "marginLeft": "10px"}),
    ])
    
    if phi_path:
        info_items.extend([
            html.P([html.Strong("Phi Path: ")], style={"marginBottom": "3px"}),
            html.P([html.Code(phi_path, style={"fontSize": "10px", "wordBreak": "break-all"})],
                   style={"marginBottom": "0", "marginLeft": "10px"})
        ])
    
    info = html.Div(info_items)
    
    # 이미지가 없으면 이전 상태 유지
    if not img_b64:
        return no_update, no_update, html.Div([
            info,
            html.P("⚠️ Image not found", 
                   style={"color": "red", "fontStyle": "italic", "marginTop": "10px"})
        ])
    
    # 이미지 업데이트
    img_src = img_b64 if img_b64 else no_update
    phi_img_src = phi_img_b64 if phi_img_b64 else no_update
    
    return img_src, phi_img_src, info

if __name__ == "__main__":
    print("\n" + "="*60)
    print(f"🚀 Starting Dash app on http://0.0.0.0:{args.port}")
    print("="*60)
    print("\n💡 Tips:")
    print("  - Hover over points to see image previews")
    print("  - Use tabs to switch between PCA and t-SNE views")
    print("  - Points are colored by hospital")
    print(f"  - Total visualized points: {len(df_plot)}")
    print("\n🛑 Press Ctrl+C to stop the server\n")
    print("="*60 + "\n")
    
    app.run(host="0.0.0.0", port=args.port, debug=False)
