## Updating the component diagram

Source: `diagram/component_diagram.plantuml`

Render SVG (headless):

```sh
mkdir -p .tmp
java -Djava.awt.headless=true -Djava.io.tmpdir="$(pwd)/.tmp" -Duser.home="$(pwd)/.tmp" \
  -jar .tools/plantuml/plantuml.jar -tsvg diagram/component_diagram.plantuml
```

Render PDF (for LaTeX `\includegraphics`):

```sh
rsvg-convert -f pdf -o diagram/component_diagram.pdf diagram/component_diagram.svg
```
