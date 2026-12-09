# swin_uper / run_01_swin_uper_tuned

Trang thai: `completed` (2026-12-08T20:00:29.054484)

## Provenance

- **Project commit:** `7008a61b3206473a43996ef52a4594d7521a3a99`
- **Backbone:** `swin_base_patch4_window7_224` (ImageNet pretrained via `timm==1.0.30`)
- **Dataset:** Vietnam Document Forgery V02 (`thaihon39/vietnam-document-forgery-v02`)
- **Manifest SHA-256:** `840de16e2301f1f43b11a8862e839c591698b4b711ef2e8d6d85681d5cef31c0`
- **Best checkpoint (`best.pth`) SHA-256:** `7bf0390a1a4c216f7dd0dd8bc6e69728f76b637fc4fcbd310a3304964b5ec608`
- **Last checkpoint (`last.pth`) SHA-256:** `c9fb7361f6e3390a0e1f5dbb7b27df1e090f69cbe487df851de1e43d83af48f1`
- **Seed / Hardware:** `seed=42` | `Tesla T4` | PyTorch `2.11.0+cu130`

## Gioi han

- Mo hinh RGB-only (khong co nhanh tan so DCT/Q-table nhu DTD/CAT-Net); do ben vung nen JPEG dua vao tang cuong du lieu trong luc huan luyen.
- Nhan mat na la Rectangle ROI Mask, khong phai mat na tung net chu.
- Chua kiem chung duoc donor leakage cua lop Splicing do thieu metadata tai lieu nguon cho.
- Khong co checkpoint zero-shot document-forgery chinh thuc cho Swin-UPer (Buoc 3 ghi nhan `N/A`).
