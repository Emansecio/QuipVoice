<p align="center">
  <img src="docs/images/logo.png" width="88" height="88" alt="Logo do Quip Voice" />
</p>

<h1 align="center">Quip Voice</h1>

<p align="center">
  Ditado por voz minimalista e 100% offline para macOS Apple Silicon, com streaming local e aprendizado contínuo.
</p>

<p align="center">
  <a href="README.md">Read in English</a> &nbsp;·&nbsp; <strong>Português (BR)</strong>
</p>

---

## Sobre o projeto

Segure **Option esquerdo** em qualquer aplicativo do Mac, fale normalmente e solte. O Quip transcreve tudo localmente com o [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Zipformer INT4), cola direto no campo ativo (ou salva no `Cmd+V`) e aprende automaticamente com qualquer correção que você fizer logo depois.

O aplicativo foi escrito em **[Blood](https://github.com/anomalyco/blood)** com uma ponte nativa enxuta em Objective-C para Metal, CoreAudio e Acessibilidade no macOS. Inspirado em [Hex](https://github.com/anomalyco/hex) e [Handy](https://github.com/cjpais/Handy), herdando a base de ditado e memória do [HexDroid](https://github.com/Emansecio/HexDroid).

<p align="center">
  <img src="docs/images/overlay-pill.png" width="148" alt="Pílula flutuante transparente do Quip" />
</p>

## Como funciona

<p align="center">
  <img src="docs/images/architecture-flow.png" width="760" alt="Pipeline de streaming offline do Quip Voice no Apple Silicon" />
</p>

- **Segure Option esquerdo:** um `CGEventTap` global abre a pílula transparente de `118 × 30 pt` sem roubar foco.
- **Captura sem alocações:** `AudioQueue` em 16 kHz reutilizado envia blocos de 16 ms para um ring buffer SPSC pré-alocado.
- **Streaming local:** o TinyASR roda nos núcleos de performance Apple Silicon via GCD junto com Silero VAD, TinyLID e TinyPar.
- **Memória contínua:** ao corrigir uma palavra colada em até 20 segundos, o Quip identifica a diferença fonética e reforça o termo direto na busca BPE do modelo.
- **Entrega imediata:** cola automaticamente no campo focado ou copia para o `Cmd+V`, registrando tudo no Histórico.

## Desempenho e memória

<p align="center">
  <img src="docs/images/performance-metrics.png" width="680" alt="Métricas reais de latência e RAM do Quip Voice no Apple Silicon" />
</p>

- **~16 ms na abertura do áudio a quente** usando `AudioQueue` reutilizado (contra 2.424 ms no `AVAudioEngine` frio).
- **HUD líquido a 120 Hz** com física contínua de ataque/descida durante a fala e zero wakeups em repouso.
- **73 MB de RAM em standby** na barra de menu, descarregando as superfícies Metal da janela principal e liberando páginas após a hibernação do TinyASR.
- **Privacidade total:** áudio, modelos, histórico e vocabulário aprendido ficam apenas no seu Mac.

## Interface

Visual escuro minimalista renderizado em Metal nativo pelo Blood, dividido em quatro telas diretas: **Configurações**, **Modelos**, **Histórico** e **Memória**.

<p align="center">
  <img src="docs/images/screen-settings.png" width="46%" alt="Tela de Configurações do Quip" />
  &nbsp;
  <img src="docs/images/screen-models.png" width="46%" alt="Tela de Modelos do Quip" />
</p>

## Estrutura de módulos

- `src/platform/`: ponte macOS enxuta (`quip_bridge.m`, `quip_bridge.h`, `bridge_ffi.blood`) para microfone, `CGEventTap`, colagem via Acessibilidade, observador pós-edição, barra de menu e fila do TinyASR.
- `src/memory/`: motor offline de aprendizado contínuo, diff fonético PT/EN, resgate de termos compostos e contexto BPE em 3 níveis.
- `src/dictation/`: pontuação contextual, limpeza de vícios de fala e capitalização inteligente.
- `src/state/`: persistência local em JSON para configurações, histórico e catálogo de pacotes TinyASR.
- `src/ui/`: tokens visuais, janela principal com sidebar e pílula flutuante `OverlayHud`.

## Como compilar e executar (macOS Apple Silicon)

Requer macOS 15+ em Apple Silicon e a toolchain [Blood](https://github.com/anomalyco/blood) disponível no `PATH`. Os modelos compactados `en-es-it-pt` (INT4) e a biblioteca estática do TinyASR já acompanham o repositório para build imediato.

```bash
export PATH="$HOME/.blood/bin:$PATH"
blood check
blood test
bash scripts/bundle_app.sh
open dist/Quip.app
```

Na primeira execução, libere **Microfone**, **Acessibilidade** e **Monitoramento de entrada** em **Configurações**. Se existir um certificado local de assinatura no Keychain, `bundle_app.sh` assina o app com ele automaticamente para manter as permissões entre rebuilds.

## Licença

MIT, veja [LICENSE](LICENSE).
