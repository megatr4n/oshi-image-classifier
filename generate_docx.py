"""Generate a polished Word (.docx) lab report with embedded charts and lively explanations."""

from __future__ import annotations

from html import escape
from pathlib import Path
import zipfile
from PIL import Image


EMU_PER_INCH = 914400
MAX_IMG_WIDTH_IN = 6.2


def _p(text: str, style: str = "Normal", bold: bool = False, italic: bool = False, space_after: int = 120) -> str:
    rpr = ""
    if bold or italic:
        b_xml = "<w:b/>" if bold else ""
        i_xml = "<w:i/>" if italic else ""
        rpr = f"<w:rPr>{b_xml}{i_xml}</w:rPr>"
    return (
        f'<w:p><w:pPr><w:pStyle w:val="{style}"/>'
        f'<w:spacing w:after="{space_after}" w:line="276" w:lineRule="auto"/></w:pPr>'
        f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    )


def _bullet(lead: str, body: str) -> str:
    return (
        '<w:p><w:pPr><w:pStyle w:val="Normal"/>'
        '<w:ind w:left="420" w:hanging="220"/>'
        '<w:spacing w:after="100" w:line="276" w:lineRule="auto"/></w:pPr>'
        '<w:r><w:t xml:space="preserve">•  </w:t></w:r>'
        f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{escape(lead)}</w:t></w:r>'
        f'<w:r><w:t xml:space="preserve">{escape(body)}</w:t></w:r></w:p>'
    )


def _image_block(rel_id: str, doc_id: int, img_path: Path, caption: str) -> str:
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    cx = int(MAX_IMG_WIDTH_IN * EMU_PER_INCH)
    cy = int(cx * (h_px / w_px))
    max_h = int(4.4 * EMU_PER_INCH)
    if cy > max_h:
        cy = max_h
        cx = int(cy * (w_px / h_px))

    img_xml = (
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:before="80" w:after="60"/></w:pPr>'
        "<w:r><w:drawing>"
        '<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{doc_id}" name="Image{doc_id}"/>'
        "<wp:cNvGraphicFramePr>"
        '<a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/>'
        "</wp:cNvGraphicFramePr>"
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        "<pic:nvPicPr>"
        f'<pic:cNvPr id="{doc_id}" name="{escape(img_path.name)}"/>'
        "<pic:cNvPicPr/>"
        "</pic:nvPicPr>"
        "<pic:blipFill>"
        f'<a:blip r:embed="{rel_id}"/>'
        "<a:stretch><a:fillRect/></a:stretch>"
        "</pic:blipFill>"
        "<pic:spPr>"
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        "</pic:spPr>"
        "</pic:pic>"
        "</a:graphicData>"
        "</a:graphic>"
        "</wp:inline>"
        "</w:drawing></w:r></w:p>"
    )
    cap_xml = (
        '<w:p><w:pPr><w:jc w:val="center"/><w:spacing w:after="160"/></w:pPr>'
        '<w:r><w:rPr><w:i/><w:color w:val="555555"/><w:sz w:val="20"/></w:rPr>'
        f'<w:t xml:space="preserve">{escape(caption)}</w:t></w:r></w:p>'
    )
    return img_xml + cap_xml


def _table(headers: list[str], rows: list[list[str]]) -> str:
    col_widths = [2400, 1400, 1300, 1300, 1300, 1300]
    borders = (
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="B0BEC5"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="607D8B"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CFD8DC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tbl_pr = (
        f'<w:tblPr><w:tblW w:w="{sum(col_widths)}" w:type="dxa"/>'
        f'{borders}<w:tblCellMar>'
        '<w:top w:w="90" w:type="dxa"/><w:bottom w:w="90" w:type="dxa"/>'
        '<w:left w:w="120" w:type="dxa"/><w:right w:w="120" w:type="dxa"/>'
        '</w:tblCellMar></w:tblPr>'
    )

    def make_row(cells: list[str], is_header: bool = False, shade: str | None = None) -> str:
        tr = "<w:tr>"
        for i, val in enumerate(cells):
            w = col_widths[i]
            fill = f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>' if shade else ""
            rpr = '<w:rPr><w:b/><w:color w:val="FFFFFF"/></w:rPr>' if is_header else (
                '<w:rPr><w:b/></w:rPr>' if i in (0, 3) and shade == "E8F8F5" else ""
            )
            jc = "left" if i == 0 else "right"
            tr += (
                f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{fill}</w:tcPr>'
                f'<w:p><w:pPr><w:jc w:val="{jc}"/><w:spacing w:after="0"/></w:pPr>'
                f'<w:r>{rpr}<w:t xml:space="preserve">{escape(val)}</w:t></w:r></w:p></w:tc>'
            )
        tr += "</w:tr>"
        return tr

    body = make_row(headers, is_header=True, shade="2C3E50")
    for idx, row in enumerate(rows):
        bg = "E8F8F5" if idx == len(rows) - 1 else ("F8F9F9" if idx % 2 == 1 else None)
        body += make_row(row, is_header=False, shade=bg)

    return f"<w:tbl>{tbl_pr}{body}</w:tbl>" + _p("", space_after=80)


def build_docx(root: Path, out_docx: Path) -> None:
    results = root / "results"
    images = [
        ("rIdImg1", results / "dataset_samples.png"),
        ("rIdImg2", results / "accuracy_and_training.png"),
        ("rIdImg3", results / "predictions_comparison.png"),
        ("rIdImg4", results / "confusion_matrix.png"),
        ("rIdImg5", results / "cnn_feature_maps.png"),
    ]

    blocks: list[str] = []
    # Title
    blocks.append(_p("ЛАБОРАТОРНА РОБОТА З ПРЕДМЕТА «ОСНОВИ ШТУЧНОГО ІНТЕЛЕКТУ»", style="Subtitle", space_after=60))
    blocks.append(_p("Як навчити комп'ютер розуміти, що на картинці: порівняння 3 моделей на одному датасеті", style="Title", space_after=180))

    # Section 1
    blocks.append(_p("1. Про що ця робота простими словами", style="Heading1", space_after=100))
    blocks.append(_p(
        "Усі ми звикли, що людина одним поглядом відрізняє будинок від автомобіля чи ракету від ялинки. "
        "Але для комп'ютера будь-яка картинка — це просто велика таблиця чисел (яскравість червоного, зеленого і синього кольорів у кожній точці). "
        "Головна мета цієї лабораторної роботи — показати, як за допомогою Python можна навчити штучний інтелект бачити в цих числах реальні об'єкти."
    ))
    blocks.append(_p(
        "Щоб дослідження було цікавим і наочним, я взяв один спільний набір картинок і перевірив на ньому одразу три різні моделі — "
        "від найпростішої до сучасної згорткової нейромережі. Важлива фішка проєкту в тому, що всі алгоритми написані з нуля на чистому NumPy "
        "без готових бібліотек на кшталт PyTorch чи TensorFlow. Це дає змогу не просто запустити чорну скриньку, а реально розуміти, що відбувається всередині на кожному кроці."
    ))

    # Section 2
    blocks.append(_p("2. Наш датасет: на чому вчились моделі", style="Heading1", space_after=100))
    blocks.append(_p(
        "Щоб чесно порівняти моделі між собою, їм потрібне однакове «домашнє завдання» та однаковий «екзамен». "
        "Для цього в проєкті створено єдиний набір даних із 2 800 кольорових зображень розміром 28×28 пікселів. "
        "У ньому порівну зібрано 8 зрозумілих візуальних класів: Сонце, Будинок, Дерево, Авто, Зірка, Серце, Ракета та Місяць."
    ))
    blocks.append(_p(
        "Чому це не надто легка задача? Якби всі ракети чи зірки були приклеєні строго по центру на однаковому білому фоні, то навіть примітивний алгоритм вивчив би їх за секунду. "
        "Тому ми ускладнили умови максимально близько до життя: на кожній картинці об'єкт випадково зсувається вбік, трохи повертається, змінює розмір, має різні відтінки, світлий або темний фон і невеликий шум."
    ))
    blocks.append(_image_block("rIdImg1", 1, results / "dataset_samples.png", "Рисунок 1 — Приклади картинок зі спільного датасету (8 класів із зсувами, поворотами та різним фоном)."))
    blocks.append(_p(
        "Весь датасет чесно поділено на три частини без перетину: 70% (1 959 картинок) моделі використовують для навчання, 15% (420 картинок) — для підказки, коли краще зупинитися (валідація), "
        "а останні 15% (421 картинка) — це фінальний екзамен (тест), якого моделі не бачили жодного разу до моменту оцінювання."
    ))

    # Section 3
    blocks.append(_p("3. Три моделі: як вони поступово стають розумнішими", style="Heading1", space_after=100))
    blocks.append(_p(
        "Коли дані готові, переходимо до найцікавішого — самих моделей. Кожна наступна архітектура вирішує слабке місце попередньої."
    ))

    blocks.append(_p("Крок 1. Лінійна модель (Linear Softmax) — просто дивиться на пікселі", style="Heading2", space_after=60))
    blocks.append(_p(
        "Перша модель найпростіша (18 824 параметри). Вона розрізає картинку в один довгий рядок чисел і множить кожен піксель на свою вагу. "
        "Грубо кажучи, вона запам'ятовує приблизно так: «якщо в центрі багато червоного — мабуть, серце; якщо знизу зелене — дерево». "
        "Як тільки зірка чи будинок трохи зсувається до краю картинки або змінює фон на темний, така проста логіка одразу починає помилятися."
    ))

    blocks.append(_p("Крок 2. Нейронна мережа MLP — шукає складніші поєднання", style="Heading2", space_after=60))
    blocks.append(_p(
        "Щоб навчити модель гнучкості, другою ми поставили повнозв'язну нейромережу (MLP) з двома прихованими шарами на 128 та 64 нейрони. "
        "Вона вже вміє будувати нелінійні правила та легше ігнорує колір фону. Але в неї є інша проблема: щоб пов'язати кожен піксель із кожним нейроном, "
        "мережі знадобилося аж 309 960 параметрів — вона стала важкою, але все одно не розуміє геометричної форми, бо не бачить, які пікселі є сусідами."
    ))

    blocks.append(_p("Крок 3. Згорткова нейромережа (CNN) — справжній комп'ютерний зір", style="Heading2", space_after=60))
    blocks.append(_p(
        "Третя модель створена спеціально для картинок. Замість того щоб вчити окремі ваги для кожної точки екрана, CNN використовує маленькі віконця-фільтри розміром 3×3 пікселі. "
        "Такий фільтр ковзає по всій картинці: перший шар знаходить прості лінії, кути та краї, а другий складає з них деталі — дах будинку, колеса автомобіля або полум'я ракети. "
        "Після кожного згорткового шару стоїть операція стиснення (MaxPool 2×2), яка залишає тільки найголовніші ознаки."
    ))
    blocks.append(_p(
        "Головна суперсила CNN у тому, що їй байдуже, в лівому куті намальована ракета чи в правому — фільтр впізнає її всюди. "
        "І при цьому в нашій CNN лише 41 936 параметрів — майже у 7,4 раза менше, ніж у MLP!"
    ))

    # Section 4
    blocks.append(_p("4. Як проходило навчання та перевірка чесності результатів", style="Heading1", space_after=100))
    blocks.append(_p(
        "Перед стартом основного експерименту ми окремо перевірили всю математику моделей автотестом скінченних різниць (tests/test_gradients.py). "
        "Він довів, що зворотне поширення помилки у всіх трьох моделях працює без єдиного багу. Далі всі моделі стартували з випадкових чисел і чесно вчилися за допомогою адаптивного алгоритму AdamW."
    ))
    blocks.append(_p(
        "На рисунку нижче видно дві речі: праворуч — як по епохах зростала точність на валідації (зелена лінія CNN одразу випередила конкурентів), "
        "а ліворуч — фінальна точність на тестових картинках."
    ))
    blocks.append(_image_block("rIdImg2", 2, results / "accuracy_and_training.png", "Рисунок 2 — Підсумкова точність на тесті (зліва) та динаміка навчання моделей по епохах (справа)."))

    # Section 5
    blocks.append(_p("5. Результати експерименту: цифри й живі приклади", style="Heading1", space_after=100))
    blocks.append(_p(
        "Перейдемо від графіків навчання до фінальних цифр на відкладеній тестовій вибірці (421 картинка). "
        "Усі результати на 100% реальні й обчислені безпосередньо під час прогону програми main.py:"
    ))
    blocks.append(_table(
        ["Модель", "Параметрів", "Час", "Test Accuracy", "Top-2 Acc", "Test Loss"],
        [
            ["1. Linear Softmax (Базова)", "18 824", "2.35 с", "88.60%", "97.62%", "0.3052"],
            ["2. Neural MLP (Повнозв'язна)", "309 960", "13.56 с", "91.69%", "99.52%", "0.1460"],
            ["3. CNN (Згорткова мережа)", "41 936", "68.70 с", "99.52%", "100.00%", "0.0092"],
        ],
    ))
    blocks.append(_p(
        "Цифри чудово підтверджують теорію, але найкраще прогрес видно на живих прикладах. На наступній ілюстрації показано по одній реальній тестовій картинці з кожного класу та прогнози всіх трьох моделей:"
    ))
    blocks.append(_image_block("rIdImg3", 3, results / "predictions_comparison.png", "Рисунок 3 — Порівняння відповідей трьох моделей на однакових тестових зображеннях."))
    blocks.append(_p(
        "Якщо придивитися до картинки, одразу зрозуміло, чому виросла точність. Наприклад, «Зірку» та «Місяць» перші дві моделі сплутали з «Сонцем» і «Зіркою», бо вони мають схожий жовтий колір. "
        "Лінійна модель також помилилася на «Будинку» й «Ракеті». А згорткова мережа (CNN) впізнала всі показані об'єкти з упевненістю 99–100%."
    ))
    blocks.append(_p(
        "Щоб побачити повну картину по всіх 421 тестових картинках, ми побудували матриці помилок для найпростішої моделі (Linear) та найсильнішої (CNN):"
    ))
    blocks.append(_image_block("rIdImg4", 4, results / "confusion_matrix.png", "Рисунок 4 — Матриця помилок: зліва видно плутанину лінійної моделі на жовтих об'єктах, справа — майже ідеальну діагональ CNN."))
    blocks.append(_p(
        "Наостанок варто зазирнути всередину самої CNN, щоб зрозуміти, за рахунок чого вона працює так точно. На рисунку 5 показано вхідну картинку «Ракета» та 6 карт ознак із першого згорткового шару:"
    ))
    blocks.append(_image_block("rIdImg5", 5, results / "cnn_feature_maps.png", "Рисунок 5 — Як CNN бачить ракету зсередини: окремі фільтри самі навчилися виділяти ніс, ілюмінатор, крила та полум'я."))

    # Section 6
    blocks.append(_p("6. Висновки", style="Heading1", space_after=100))
    blocks.append(_p(
        "Підсумовуючи проведену лабораторну роботу на єдиному датасеті з 2 800 зображень, можна зробити три головні висновки:"
    ))
    blocks.append(_bullet("Кожне наступне покоління моделей реально покращило якість: ", "точність на тестовій вибірці зросла з 88.60% (Linear) до 91.69% (MLP) і досягла 99.52% у згортковій мережі (CNN), а помилка Loss зменшилась у 33 рази (з 0.3052 до 0.0092)."))
    blocks.append(_bullet("Правильна архітектура важливіша за кількість параметрів: ", "хоча CNN має майже в 7,4 раза менше параметрів, ніж MLP (41 936 проти 309 960), вона значно точніша, бо враховує просторову форму об'єктів і не боїться зсувів."))
    blocks.append(_bullet("Прозора реалізація з нуля: ", "самостійна реалізація прямого і зворотного проходу на чистому NumPy (разом із перевіркою градієнтів) наочно показала, як матричні операції та згорткові фільтри перетворюють звичайний набір пікселів на осмислене розпізнавання образів."))

    body_xml = "".join(blocks)
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
        f"<w:body>{body_xml}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1134" w:right="1134" w:bottom="1134" w:left="1134" w:header="708" w:footer="708" w:gutter="0"/>'
        "</w:sectPr></w:body></w:document>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
        '<w:sz w:val="22"/><w:color w:val="1F2937"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
        '<w:name w:val="Normal"/></w:style>'
        '<w:style w:type="paragraph" w:styleId="Title">'
        '<w:name w:val="Title"/><w:basedOn w:val="Normal"/>'
        '<w:rPr><w:b/><w:sz w:val="36"/><w:color w:val="1B365D"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Subtitle">'
        '<w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/>'
        '<w:rPr><w:b/><w:sz w:val="20"/><w:color w:val="2E86C1"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading1">'
        '<w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:spacing w:before="220" w:after="80"/><w:keepNext/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="28"/><w:color w:val="1B4F72"/></w:rPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Heading2">'
        '<w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>'
        '<w:pPr><w:spacing w:before="140" w:after="60"/><w:keepNext/></w:pPr>'
        '<w:rPr><w:b/><w:sz w:val="24"/><w:color w:val="2874A6"/></w:rPr></w:style>'
        '</w:styles>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )

    img_rels = "\n".join(
        f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{p.name}"/>'
        for rid, p in images
    )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        f"{img_rels}"
        '</Relationships>'
    )

    with zipfile.ZipFile(out_docx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        for _, img_path in images:
            zf.write(img_path, f"word/media/{img_path.name}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    out_file = project_root / "Lab_OSHI_Report.docx"
    build_docx(project_root, out_file)
    print(f"Created: {out_file}")
