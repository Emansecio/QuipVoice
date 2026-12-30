# DESIGN.md: Quip Voice (Quip)

Contrato visual do **Quip Voice** baseado no sistema **Google Luminous Design** (modo `Operate`).

## Contexto do produto

- **Produto:** Quip Voice (identidade visual centrada em **Quip**)
- **Modo predominante:** `Operate`
- **Publico e tarefa principal:** Usuario de macOS Apple Silicon que segura `Option` esquerdo para ditar com streaming local (TinyASR) e abre a janela Quip para ajustar microfone/modelo, copiar historico ou gerenciar a memoria de correcoes em menos de 10 segundos.
- **Adjetivos da marca:** veloz, silencioso, preciso, direto
- **Espectro luminoso:** `Gemini Core` (`#4285F4`, `#8B5CF6`, `#D946EF`)
- **Movimento de assinatura:** borda espectral fina (`1,5 px`) com halo difuso que acende na pilula flutuante Quip apenas enquanto `Option` esquerdo esta pressionado e o audio e transcrito em streaming; em standby o app opera com zero animacoes e 0 wakeups.

## Tokens (fonte unica da verdade)

```yaml
theme: dark-luminous
colors:
  bg_canvas: "#050507"
  bg_surface_1: "#0E0F12"
  bg_surface_2: "#16181D"
  bg_surface_3: "#1F2229"
  bg_surface_4: "#282C35"
  bg_glass: "rgba(22, 24, 29, 0.88)"
  border_subtle: "rgba(255, 255, 255, 0.08)"
  border_hover: "rgba(255, 255, 255, 0.16)"
  border_strong: "rgba(255, 255, 255, 0.24)"
  text_display: "#F8F9FA"
  text_primary: "#E8EAED"
  text_secondary: "#9AA0A6"
  text_muted: "#8E959E"
  text_disabled: "#5F6368"
  accent_focus: "#8AB4F8"
  accent_violet: "#C4B5FD"
  accent_magenta: "#F0ABFC"
  caret_color: "#4285F4"
  cta_gradient_start: "#2563EB"
  cta_gradient_end: "#7C3AED"
  status_success: "#81C995"
  status_warning: "#FDD663"
  status_error: "#F28B82"
  status_error_border: "rgba(242, 139, 130, 0.55)"
typography:
  font_sans: "SF Pro Text / Google Sans Flex"
  font_mono: "SF Mono / Google Sans Code"
  body_steps: 3 # title (22px), body (14-15px), sm (13px); xs (12px) restrito a metadados/controles compactos
  casing: "sentence-case"
geometry:
  sidebar_width: "212px"
  window_default: "920x620"
  window_min: "760x500"
  card_radius: "14px"
  control_radius: "10px"
  pill_radius: "9999px"
  overlay_pill_size: "118x30"
  overlay_window_kind: "OverlayHud (transparent)"
  concentric_rule: "R_outer = R_inner + gap (gap <= 24px)"
controls:
  btn_height_desktop: "32px"
  chip_height_desktop: "28px"
  seg_height_desktop: "28px"
  sidebar_item_height: "34px"
motion:
  keyboard_actions_animated: false
  idle_wakeups: 0
  spectral_halo_trigger: "recording_or_finalizing_only"
```

## Arquitetura das 4 paginas e da pilula flutuante

1. **Sidebar silenciosa (`#0E0F12`, `212 px`):** marca **Quip** no topo, 4 itens diretos (**Configuracoes**, **Modelos**, **Historico**, **Memoria**) e indicador discreto de estado do motor TinyASR na base (sem badges neon nem emojis).
2. **Configuracoes:** selecao do microfone nativo, atalho fixo `Option esquerdo` (com indicador de permissao de Microfone e Acessibilidade e botao para abrir Ajustes do Sistema), idioma (`Auto`, `PT`, `EN`, `ES`, `IT`), modo de entrega (`Colar no campo ativo ou copiar`), limpeza de preenchimento, som sutil e hibernacao automatica de RAM em standby.
3. **Modelos:** pacote ativo **TinyASR** (`en-es-it-pt`, INT4, 31 MB), status de `Silero VAD`, `TinyLID` e `TinyPar`, memoria em uso vs standby, acao unica para aquecer/hibernar e abrir pasta de modelos (com catalogo opcional de pacotes adicionais TinyASR).
4. **Historico:** busca simples, lista de transcricoes recentes com horario, idioma, duracao, modo (`Colado` ou `Clipboard`), botao direto **Copiar** e acao **Corrigir na memoria** para ensinar uma correcao a partir de qualquer transcricao.
5. **Memoria:** barra unica para adicionar termo ou regra (`errado = Certo`), fila de **Correcoes aprendidas** (capturadas automaticamente apos edicao no campo com `Promover` / `Ignorar`), lista de **Vocabulario e regras salvas** e lista de **Termos frequentes**.
6. **Pilula flutuante Quip (`OverlayHud` transparente, `118 x 30 pt`):** invisivel em repouso (pre-criada oculta para abertura imediata); ao segurar `Option` esquerdo surge centralizada acima do Dock com vidro escuro (`rgba(14, 15, 18, 0.92)`), borda espectral fina `1,5 px` e 11 barras reativas a voz; ao soltar exibe 3 pontos violeta durante o pass final e confirma `Colado` ou `Cmd+V` antes de recolher.

## Orcamento visual e anti-slop

- Maximo **2 pontos focais luminosos** por superficie (item ativo / acao primaria na janela; borda espectral na pilula durante gravacao).
- Minimo `40%` de espaco negativo util em cada tela.
- Zero emojis, zero eyebrows em ALL CAPS, zero cards aninhados, zero travessoes, zero dados ficticios.
- Sentence case em todos os titulos, abas e botoes.

## Changelog

- `2026-12-30`: Criacao inicial do contrato Quip Voice (Google Luminous Design, modo Operate).
